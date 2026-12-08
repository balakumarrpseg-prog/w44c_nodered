"""
updateSensorInfoAI.py

Same idea as updateSensorInfo.py, but the values are AI predictions.
Updates SensorInfoAI.csv, then copies it to SensorInfo.csv (the file the heatmaps read).

    Log    (input)  : logs/sensor_data.csv
    Model  (input)  : data/models/sensor/model.joblib   (made by train_sensor_model.py)
    Layout (input)  : data/SensorInfoRaw.csv     (master: Sensor, x/y coordinates, key)
    Output          : data/SensorInfoAI.csv      (same columns as SensorInfoRaw.csv)
    Active copy     : data/SensorInfo.csv        (copy of SensorInfoAI.csv)
    Prediction log  : ai_logs/ai_predictions.csv  (appended; timestamp,sensor,T,H,Co2)

Values written to SensorInfoAI.csv:
    key sensors (key = 1)   -> their own latest measured reading
    all other sensors       -> predicted from the key sensors
    sensors without a model -> old values kept (blank if there never were any)

Sensor/coordinate/key columns always follow SensorInfoRaw.csv, so edit the layout
there (SensorInfo.csv is overwritten on every update). The timestamp column holds the time of the newest key reading used.

Prediction log: every run appends the predicted values (non-key sensors only) to
ai_logs/ai_predictions.csv, stamped with the time of the newest key reading used.
Nothing is appended when that time is already in the log (key sensors have not
reported since the last run). The log is meant to be compared with the real
readings in logs/ (combine all csv files in each folder; see ai_logs/ and logs/).

NOTE: no check yet for key sensors that stopped reporting (max_age = 0 below);
      this will be added separately.

Usage:
    python updateSensorInfoAI.py [--log ...] [--sensors ...] [--out ...] [--active ...] [--model ...] [--ai-log ...]
"""
import argparse
import os
import shutil
import sys

import pandas as pd

import predict_sensor_model as predict_model  # same folder; also sets cwd to the W44C folder
from updateSensorInfo import load_latest_readings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)  # always run with the W44C folder as working directory

DEFAULT_LOG = os.path.join(SCRIPT_DIR, 'logs', 'sensor_data.csv')
DEFAULT_SENSORS = os.path.join(SCRIPT_DIR, 'data', 'SensorInfoRaw.csv')
DEFAULT_ACTIVE = os.path.join(SCRIPT_DIR, 'data', 'SensorInfo.csv')
DEFAULT_OUT = os.path.join(SCRIPT_DIR, 'data', 'SensorInfoAI.csv')
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, 'data', 'models', 'sensor', 'model.joblib')
DEFAULT_AILOG = os.path.join(SCRIPT_DIR, 'ai_logs', 'ai_predictions.csv')

VALUE_COLUMNS = ['T', 'H', 'Co2', 'timestamp', 'bat']
FIXED_COLUMNS = ['Sensor', 'x-coordinate', 'y-coordinate', 'key']
MAX_AGE_MIN = 0  # 0 = don't check how old the key readings are (to be added later)


def append_prediction_log(path, time_stamp, predictions):
    """Append one row per predicted sensor. Returns False if this key-reading time is
    already in the log (nothing appended)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.isfile(path) and os.path.getsize(path) > 0
    if exists:
        with open(path, 'rb') as f:               # read only the last line
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 200))
            last = f.read().decode('utf-8', 'ignore').strip().splitlines()[-1]
        if last.split(',')[0] == time_stamp:
            return False
    rows = pd.DataFrame([{'timestamp': time_stamp, 'sensor': s, **v}
                         for s, v in sorted(predictions.items())],
                        columns=['timestamp', 'sensor', 'T', 'H', 'Co2'])
    rows.to_csv(path, mode='a', header=not exists, index=False)
    return True


def main():
    ap = argparse.ArgumentParser(description='Update SensorInfoAI.csv with AI predictions')
    ap.add_argument('--log', default=DEFAULT_LOG)
    ap.add_argument('--sensors', default=DEFAULT_SENSORS, help='SensorInfoRaw.csv (layout)')
    ap.add_argument('--out', default=DEFAULT_OUT, help='SensorInfoAI.csv')
    ap.add_argument('--active', default=DEFAULT_ACTIVE, help='SensorInfo.csv (copy target)')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--ai-log', default=DEFAULT_AILOG, help='prediction log (appended)')
    args = ap.parse_args()

    if not os.path.isfile(args.sensors):
        sys.exit(f'ERROR: SensorInfoRaw file not found: {args.sensors}')
    try:
        res = predict_model.run_prediction(args.log, args.model, MAX_AGE_MIN)
    except predict_model.PredictError as e:
        sys.exit(f'ERROR: {e}')

    # layout comes from SensorInfo.csv; old values (if any) from the existing AI file
    info = pd.read_csv(args.sensors, skipinitialspace=True)
    info.columns = info.columns.str.strip()
    info = info.dropna(how='all')
    info['Sensor'] = info['Sensor'].astype(int)
    if 'key' not in info.columns:
        sys.exit("ERROR: SensorInfoRaw.csv has no 'key' column")
    out = info[FIXED_COLUMNS].copy()

    old = pd.DataFrame(columns=['Sensor'] + VALUE_COLUMNS)
    if os.path.isfile(args.out):
        old = pd.read_csv(args.out, skipinitialspace=True)
        old.columns = old.columns.str.strip()
        old = old.dropna(subset=['Sensor'])
        old['Sensor'] = old['Sensor'].astype(int)
    old = old.set_index('Sensor')
    for col in VALUE_COLUMNS:
        out[col] = out['Sensor'].map(old[col]) if col in old.columns else pd.NA
    out['timestamp'] = out['timestamp'].astype(object)

    measured, predicted, no_model = [], [], []
    for idx, row in out.iterrows():
        s = int(row['Sensor'])
        if s in res['inputs']:                 # key sensor: use its own measurement
            vals, bucket = res['inputs'][s], measured
        elif s in res['predictions']:          # other sensor: model output
            vals, bucket = res['predictions'][s], predicted
        else:
            no_model.append(s)
            continue
        out.at[idx, 'T'] = vals['T']
        out.at[idx, 'H'] = vals['H']
        out.at[idx, 'Co2'] = vals['Co2']
        out.at[idx, 'timestamp'] = res['time']
        bucket.append(s)

    # battery is never predicted: latest raw reading of every sensor, key or not
    latest = load_latest_readings(args.log)
    out['bat'] = out['Sensor'].map(latest['bat']).fillna(out['bat'])
    out['bat'] = pd.to_numeric(out['bat'], errors='coerce').round().astype('Int64')  # mV

    out['T'] = pd.to_numeric(out['T'], errors='coerce').round(2)
    out['H'] = pd.to_numeric(out['H'], errors='coerce').round(2)
    out['Co2'] = pd.to_numeric(out['Co2'], errors='coerce').round().astype('Int64')
    out = out[FIXED_COLUMNS + VALUE_COLUMNS]

    # temp file then replace, so a reader never sees a half-written file
    tmp_path = args.out + '.tmp'
    out.to_csv(tmp_path, index=False)
    os.replace(tmp_path, args.out)
    tmp_active = args.active + '.tmp'
    shutil.copyfile(args.out, tmp_active)
    os.replace(tmp_active, args.active)

    logged = append_prediction_log(args.ai_log, res['time'], res['predictions'])

    print(f'Key readings used (measured) : {measured}  (time {res["time"]})')
    print(f'Predicted by the model       : {predicted}')
    if no_model:
        print(f'No model (old values kept)   : {no_model}')
    print(f'Saved {args.out}')
    print(f'Copied to {args.active}')
    print(f'Prediction log: {"appended to" if logged else "already has this time, skipped"} {args.ai_log}')


if __name__ == '__main__':
    main()
