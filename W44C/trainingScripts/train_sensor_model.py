"""
train_sensor_model.py

Train models that predict T, H and Co2 of the non-key sensors from the
readings of the key sensors (key = 1 in data/SensorInfoRaw.csv).

    features : T, H, Co2 of every key sensor            (3 x n_key columns)
    targets  : T, H, Co2 of every target sensor         (one model each)

Training data : trainingData/*.csv   (timestamp,device,temp,hum,co2,bat)
Output        : data/models/sensor/model.joblib   (models + feature list, used by predict_sensor_model.py)
                data/models/sensor/metrics.csv    (validation error per target sensor / parameter)

Validation is time-based (the last --val-days days are held out), never random,
so the score reflects how the model does on unseen days.

Usage:
    python trainingScripts/train_sensor_model.py [--data DIR] [--bin 5min] [--val-days 2] [--all-sensors]
"""
import argparse
import glob
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # W44C/
os.chdir(SCRIPT_DIR)  # always run with the W44C folder as working directory

PARAMS = {'T': 'temp', 'H': 'hum', 'Co2': 'co2'}      # SensorInfo name -> log column
# readings outside these ranges are sensor glitches (log has e.g. temp = 2.0)
VALID = {'temp': (10, 35), 'hum': (15, 100), 'co2': (350, 5000)}
MIN_ROWS = 200


def load_log(folder):
    files = sorted(glob.glob(os.path.join(folder, '*.csv')))
    if not files:
        sys.exit(f'ERROR: no csv files in {folder}')
    df = pd.concat((pd.read_csv(f, skipinitialspace=True) for f in files), ignore_index=True)
    df['ts'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['sensor'] = pd.to_numeric(df['device'].astype(str).str.extract(r'(\d+)\s*$')[0], errors='coerce')
    for col in PARAMS.values():
        df[col] = pd.to_numeric(df[col], errors='coerce')
        lo, hi = VALID[col]
        df.loc[~df[col].between(lo, hi), col] = np.nan
    n0 = len(df)
    df = df.dropna(subset=['ts', 'sensor'])
    df['sensor'] = df['sensor'].astype(int)
    print(f'Loaded {n0} rows from {len(files)} files ({n0 - len(df)} unreadable dropped)')
    return df


def build_table(df, bin_size):
    """One row per time bin, one column per (sensor, parameter), e.g. 'T_5'."""
    df = df.copy()
    df['bin'] = df['ts'].dt.floor(bin_size)
    wide = df.groupby(['bin', 'sensor'])[list(PARAMS.values())].mean().unstack('sensor')
    inv = {v: k for k, v in PARAMS.items()}
    wide.columns = [f'{inv[p]}_{s}' for p, s in wide.columns]
    return wide.sort_index()


def main():
    ap = argparse.ArgumentParser(description='Train key-sensor -> other-sensor models')
    ap.add_argument('--data', default=os.path.join(SCRIPT_DIR, 'trainingData'))
    ap.add_argument('--sensors', default=os.path.join(SCRIPT_DIR, 'data', 'SensorInfoRaw.csv'))
    ap.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'data', 'models', 'sensor'))
    ap.add_argument('--bin', default='5min', help='time bin used to line up the sensors')
    ap.add_argument('--val-days', type=float, default=2.0)
    ap.add_argument('--all-sensors', action='store_true',
                    help='also train for log sensors that are not in SensorInfo.csv')
    args = ap.parse_args()

    info = pd.read_csv(args.sensors, skipinitialspace=True)
    if 'key' not in info.columns:
        sys.exit("ERROR: SensorInfoRaw.csv has no 'key' column")
    key_ids = sorted(info.loc[info['key'] == 1, 'Sensor'].astype(int))
    info_targets = sorted(info.loc[info['key'] != 1, 'Sensor'].astype(int))

    table = build_table(load_log(args.data), args.bin)
    if args.all_sensors:
        target_ids = sorted({int(c.split('_')[1]) for c in table.columns} - set(key_ids))
    else:
        target_ids = info_targets
    features = [f'{p}_{s}' for s in key_ids for p in PARAMS]
    missing = [c for c in features if c not in table.columns]
    if missing:
        sys.exit(f'ERROR: no training data for key columns {missing}')

    # a row is usable when every key reading is present
    table = table.dropna(subset=features)
    split = table.index.max() - pd.Timedelta(days=args.val_days)
    print(f'Key sensors {key_ids} | targets {target_ids} | bin {args.bin} | '
          f'{len(table)} usable rows ({table.index.min():%Y-%m-%d} .. {table.index.max():%Y-%m-%d}), '
          f'validation from {split:%Y-%m-%d %H:%M}')

    models, rows = {}, []
    for s in target_ids:
        for p in PARAMS:
            col = f'{p}_{s}'
            if col not in table.columns:
                continue
            d = table.dropna(subset=[col])
            tr, va = d[d.index <= split], d[d.index > split]
            if len(tr) < MIN_ROWS or len(va) < 20:
                print(f'  skip {col}: train {len(tr)} / val {len(va)} rows')
                continue
            X_tr, y_tr, X_va, y_va = tr[features], tr[col], va[features], va[col]

            # baseline = average of the same parameter over the key sensors
            same = [f'{p}_{k}' for k in key_ids]
            mae_base = mean_absolute_error(y_va, X_va[same].mean(axis=1))
            cand = {
                'ridge': Ridge(alpha=1.0),
                'forest': RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                                n_jobs=-1, random_state=0),
            }
            maes = {}
            for name, m in cand.items():
                m.fit(X_tr, y_tr)
                maes[name] = mean_absolute_error(y_va, m.predict(X_va))
            best = min(maes, key=maes.get)
            rows.append({'sensor': s, 'param': p, 'baseline_mae': mae_base,
                         'ridge_mae': maes['ridge'], 'forest_mae': maes['forest'],
                         'best': best, 'val_std': y_va.std(), 'train_rows': len(tr), 'val_rows': len(va)})

            # refit the winner on all data so the saved model has seen the latest days
            final = cand[best].__class__(**cand[best].get_params())
            final.fit(d[features], d[col])
            models[col] = final

    if not models:
        sys.exit('ERROR: nothing was trained')
    metrics = pd.DataFrame(rows).round(3)
    os.makedirs(args.out, exist_ok=True)
    metrics.to_csv(os.path.join(args.out, 'metrics.csv'), index=False)
    joblib.dump({'features': features, 'key_ids': key_ids, 'models': models,
                 'bin': args.bin, 'valid': VALID}, os.path.join(args.out, 'model.joblib'))

    print('\nValidation MAE (lower is better; baseline = mean of key sensors):')
    for p in PARAMS:
        m = metrics[metrics['param'] == p]
        print(f'  {p:3s} baseline {m.baseline_mae.mean():7.3f} | model {m[["ridge_mae","forest_mae"]].min(axis=1).mean():7.3f} '
              f'| spread of target (std) {m.val_std.mean():7.3f}')
    print(f'\nSaved {len(models)} models + metrics.csv to {args.out}')


if __name__ == '__main__':
    main()
