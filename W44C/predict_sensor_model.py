"""
predict_sensor_model.py

Real-time prediction: take the latest reading of every key sensor from the log
and predict T, H and Co2 of the other sensors with the models made by train_sensor_model.py.

Prints one JSON object to stdout (so Node-RED's exec node can use it directly):
    {"status": "ok", "time": "...", "inputs": {"5": {"T":..,"H":..,"Co2":..}, ...},
     "predictions": {"13": {"T":..,"H":..,"Co2":..}, ...}}
On a problem it prints {"status": "error", "message": "..."} and exits with code 1.

Usage:
    python predict_sensor_model.py [--log logs/sensor_data.csv] [--max-age 10] [--csv data/predictions.csv]

--max-age MIN : a key reading older than MIN minutes is rejected (0 = don't check).
                The models were trained on 5-minute bins, so keep this small in live use.
--csv FILE    : also write the predictions to FILE (Sensor,T,H,Co2,timestamp).
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)  # always run with the W44C folder as working directory

PARAMS = {'T': 'temp', 'H': 'hum', 'Co2': 'co2'}
TAIL_ROWS = 5000  # only the end of the log is needed


class PredictError(Exception):
    """Raised when a prediction can't be made (missing model/log, stale or missing key readings)."""


def fail(msg):
    raise PredictError(msg)


def latest_key_readings(log_path, key_ids, valid):
    df = pd.read_csv(log_path, skipinitialspace=True).tail(TAIL_ROWS)
    df.columns = df.columns.str.strip().str.lower()
    need = {'device', 'timestamp', 'temp', 'hum', 'co2'}
    if need - set(df.columns):
        fail(f'log is missing column(s): {sorted(need - set(df.columns))}')
    df['sensor'] = pd.to_numeric(df['device'].astype(str).str.extract(r'(\d+)\s*$')[0], errors='coerce')
    df['ts'] = pd.to_datetime(df['timestamp'], errors='coerce')
    for col in PARAMS.values():
        df[col] = pd.to_numeric(df[col], errors='coerce')
        lo, hi = valid[col]
        df.loc[~df[col].between(lo, hi), col] = np.nan
    df = df.dropna(subset=['sensor', 'ts'] + list(PARAMS.values()))
    df = df[df['sensor'].isin(key_ids)].sort_values('ts')
    last = df.groupby('sensor').tail(1)
    return last.set_index(last['sensor'].astype(int))


def run_prediction(log_path, model_path, max_age=10.0):
    """Return {'time', 'inputs': {sensor: {T,H,Co2}}, 'predictions': {sensor: {T,H,Co2}}}.
    Raises PredictError on any problem."""
    if not os.path.isfile(model_path):
        fail(f'model not found: {model_path} (run trainingScripts/train_sensor_model.py first)')
    if not os.path.isfile(log_path):
        fail(f'log not found: {log_path}')
    bundle = joblib.load(model_path)
    key_ids, features, models = bundle['key_ids'], bundle['features'], bundle['models']

    latest = latest_key_readings(log_path, key_ids, bundle['valid'])
    absent = [k for k in key_ids if k not in latest.index]
    if absent:
        fail(f'no valid reading for key sensor(s) {absent}')

    newest = latest['ts'].max()
    if max_age > 0:
        old = {int(k): f'{(newest - r.ts).total_seconds() / 60:.1f} min behind'
               for k, r in latest.iterrows() if (newest - r.ts) > pd.Timedelta(minutes=max_age)}
        age = (pd.Timestamp.now() - newest).total_seconds() / 60
        if old:
            fail(f'stale key reading(s): {old}')
        if age > max_age:
            fail(f'newest key reading is {age:.1f} min old (max {max_age})')

    row = {f'{p}_{s}': float(latest.loc[s, col]) for s in key_ids for p, col in PARAMS.items()}
    X = pd.DataFrame([row])[features]

    preds = {}
    for name, model in models.items():
        p, s = name.rsplit('_', 1)
        preds.setdefault(int(s), {})[p] = round(float(model.predict(X)[0]), 2 if p != 'Co2' else 0)
    if 'Co2' in {p for d in preds.values() for p in d}:
        for d in preds.values():
            if 'Co2' in d:
                d['Co2'] = int(d['Co2'])

    ts = newest.strftime('%Y-%m-%d %H:%M:%S')
    return {
        'time': ts,
        'inputs': {s: {p: float(latest.loc[s, c]) for p, c in PARAMS.items()} for s in key_ids},
        'predictions': dict(sorted(preds.items())),
    }


def main():
    ap = argparse.ArgumentParser(description='Predict non-key sensors from key sensors')
    ap.add_argument('--log', default=os.path.join(SCRIPT_DIR, 'logs', 'sensor_data.csv'))
    ap.add_argument('--model', default=os.path.join(SCRIPT_DIR, 'data', 'models', 'sensor', 'model.joblib'))
    ap.add_argument('--max-age', type=float, default=10.0)
    ap.add_argument('--csv', default=None, help='also write predictions to this csv')
    args = ap.parse_args()

    try:
        res = run_prediction(args.log, args.model, args.max_age)
    except PredictError as e:
        print(json.dumps({'status': 'error', 'message': str(e)}))
        sys.exit(1)

    if args.csv:
        out = pd.DataFrame([{'Sensor': s, **v, 'timestamp': res['time']} for s, v in res['predictions'].items()])
        tmp = args.csv + '.tmp'
        out.to_csv(tmp, index=False)
        os.replace(tmp, args.csv)

    print(json.dumps({
        'status': 'ok', 'time': res['time'],
        'inputs': {str(s): v for s, v in res['inputs'].items()},
        'predictions': {str(s): v for s, v in res['predictions'].items()},
    }))


if __name__ == '__main__':
    main()
