"""
experiment_sensor_model.py

Experiment (does NOT touch data/models/): can the sensor prediction model be
improved by
    (a) adding TIME features (time of day, weekend), and/or TREND features (the key
        sensors' average over the last 15 and 30 minutes), and
    (b) predicting a SMOOTHED target (centred 15 / 30 minute average of the target
        sensor) instead of its instantaneous reading?

Every variant uses the same rows, the same time-based validation split (last
--val-days days) and the same candidates (ridge / random forest, best on validation
is kept, as in train_sensor_model.py).

The headline number is always the error against the REAL (raw) readings, so the
variants are comparable: a model trained on a smoothed target is still judged on how
close it gets to the raw readings.  The error against the smoothed readings is shown
for context.

    features : base         T, H, Co2 of every key sensor (current model)
               +time        base + time of day (sin/cos) + weekend flag
               +time+trend  +time + 15 / 30 minute averages of the key readings
    target   : raw (1 bin), 15min (3 bins), 30min (6 bins), centred

Key readings are carried forward for up to 2 bins (10 min) when a key sensor skips a
bin; this matches live use, where the latest reading within 10 minutes is used.

Output: printed table + data/experiments/sensor_model_experiment.csv

Usage:
    python trainingScripts/experiment_sensor_model.py [--data trainingData] [--val-days 2]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_sensor_model import MIN_ROWS, PARAMS, build_table, load_log

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # W44C/
os.chdir(SCRIPT_DIR)  # always run with the W44C folder as working directory

BIN = '5min'
BIN_MIN = 5
FFILL_BINS = 2
FEATURE_SETS = ['base', '+time', '+time+trend']
WINDOWS = {'T': [1], 'H': [1, 3], 'Co2': [1, 3, 6]}   # target smoothing, in bins (1 = raw)


def make_features(keys, kind):
    out = keys.copy()
    if 'time' in kind:
        hour = keys.index.hour + keys.index.minute / 60
        out['tod_sin'] = np.sin(2 * np.pi * hour / 24)
        out['tod_cos'] = np.cos(2 * np.pi * hour / 24)
        out['weekend'] = (keys.index.dayofweek >= 5).astype(float)
    if 'trend' in kind:
        for w in (3, 6):                                   # 15 and 30 minutes
            m = keys.rolling(w, min_periods=1).mean()
            m.columns = [f'{c}_m{w * BIN_MIN}' for c in keys.columns]
            out = out.join(m)
    return out


def candidates():
    return {
        'ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        'forest': RandomForestRegressor(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=0),
    }


def main():
    ap = argparse.ArgumentParser(description='Experiment: time/trend features and smoothed targets')
    ap.add_argument('--data', default=os.path.join(SCRIPT_DIR, 'trainingData'))
    ap.add_argument('--sensors', default=os.path.join(SCRIPT_DIR, 'data', 'SensorInfoRaw.csv'))
    ap.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'data', 'experiments'))
    ap.add_argument('--val-days', type=float, default=2.0)
    args = ap.parse_args()

    info = pd.read_csv(args.sensors, skipinitialspace=True)
    key_ids = sorted(info.loc[info['key'] == 1, 'Sensor'].astype(int))
    target_ids = sorted(info.loc[info['key'] != 1, 'Sensor'].astype(int))

    table = build_table(load_log(args.data), BIN)
    full = table.reindex(pd.date_range(table.index.min(), table.index.max(), freq=BIN))  # no missing bins
    key_cols = [f'{p}_{k}' for k in key_ids for p in PARAMS]
    keys = full[key_cols].ffill(limit=FFILL_BINS)
    rows_ok = keys.notna().all(axis=1)
    split = full.index.max() - pd.Timedelta(days=args.val_days)
    feats = {kind: make_features(keys, kind) for kind in FEATURE_SETS}
    print(f'{int(rows_ok.sum())} bins with all key sensors | validation from {split:%Y-%m-%d %H:%M} | '
          f'key {key_ids} | targets {target_ids}\n')

    results, t0 = [], time.time()
    for p in PARAMS:
        for w in WINDOWS[p]:
            for kind in FEATURE_SETS:
                rec = []
                for s in target_ids:
                    col = f'{p}_{s}'
                    if col not in full.columns:
                        continue
                    raw = full[col]
                    smooth = raw.rolling(w, center=True, min_periods=1).mean() if w > 1 else raw
                    ok = rows_ok & raw.notna()
                    tr, va = ok & (full.index <= split), ok & (full.index > split)
                    if tr.sum() < MIN_ROWS or va.sum() < 20:
                        continue
                    X = feats[kind]
                    best = None
                    for name, model in candidates().items():
                        model.fit(X[tr], smooth[tr])
                        pred = model.predict(X[va])
                        mae = mean_absolute_error(raw[va], pred)       # judged against the real readings
                        if best is None or mae < best[0]:
                            best = (mae, name, pred)
                    mae_raw, name, pred = best
                    base = keys.loc[va, [f'{p}_{k}' for k in key_ids]].mean(axis=1)   # same key readings the model sees
                    rec.append({'mae_raw': mae_raw, 'mae_smooth': mean_absolute_error(smooth[va], pred),
                                'r2_raw': r2_score(raw[va], pred), 'baseline': mean_absolute_error(raw[va], base),
                                'std': raw[va].std()})
                if rec:
                    r = pd.DataFrame(rec).mean()
                    results.append({'param': p, 'features': kind,
                                    'target': 'raw' if w == 1 else f'{w * BIN_MIN}min',
                                    'n_sensors': len(rec), **r.round(3).to_dict()})
            print(f'  done {p}, target window {w * BIN_MIN} min  ({time.time() - t0:.0f}s)', flush=True)

    res = pd.DataFrame(results)
    os.makedirs(args.out, exist_ok=True)
    res.to_csv(os.path.join(args.out, 'sensor_model_experiment.csv'), index=False)
    print('\nAverage over target sensors; mae_raw = error vs the real readings (lower is better),')
    print('r2_raw = how much of the real variation is explained (1 = perfect, 0 = no better than the mean)\n')
    for p in PARAMS:
        d = res[res.param == p].drop(columns='param')
        print(f'--- {p}   (baseline = mean of key sensors: {d.baseline.mean():.3f}, spread of real values: {d["std"].mean():.3f})')
        print(d.drop(columns=['baseline', 'std', 'n_sensors']).to_string(index=False))
        print()
    print(f'Saved {os.path.join(args.out, "sensor_model_experiment.csv")}')


if __name__ == '__main__':
    main()
