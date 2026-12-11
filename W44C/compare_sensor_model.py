"""
compare_sensor_model.py

Compare the logged AI predictions with the real readings.

    Real readings : every csv in logs/      (sensor_data.csv, sensor_log_*.csv, ...)
    AI predictions: every csv in ai_logs/    (ai_predictions.csv, ...)

Each prediction (timestamp, sensor) is matched to the real reading of the SAME
sensor that is closest in time, if it is within --tolerance minutes. Real readings
outside the plausible ranges used for training are ignored.

Output (printed, and saved in data/sensorPrediction/, see --out):
    ai_comparison.csv        per sensor and quantity: n, MAE, RMSE, bias (predicted - real)
    ai_comparison_pairs.csv  every matched pair

Plots (same folder):
    ai_comparison.png        predicted vs real scatter (only with --plot)
    ai_timeseries_<T|H|Co2>.png   value-vs-time of the last --last predictions and the
                             real readings, one panel per sensor (only with --timeseries)
    ai_timeseries_sensor<N>.png   same for one sensor, T/H/Co2 stacked (--timeseries --sensor N)

Usage:
    python compare_sensor_model.py [--logs logs] [--ai-logs ai_logs] [--tolerance 5]
                                   [--since "2026-11-20 00:00"] [--plot]
                                   [--timeseries] [--last 100] [--sensor 14] [--auto-y] [--no-key]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from trainingScripts.train_sensor_model import PARAMS, VALID  # same quantities / plausible ranges as training

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)  # always run with the W44C folder as working directory


def read_folder(folder):
    files = sorted(glob.glob(os.path.join(folder, '*.csv')))
    if not files:
        sys.exit(f'ERROR: no csv files in {folder}')
    frames = []
    for f in files:
        d = pd.read_csv(f, skipinitialspace=True)
        d.columns = d.columns.str.strip()
        frames.append(d)
    print(f'{folder}: {len(files)} file(s)')
    return pd.concat(frames, ignore_index=True)


def load_real(folder):
    df = read_folder(folder)
    df.columns = df.columns.str.lower()
    df['sensor'] = pd.to_numeric(df['device'].astype(str).str.extract(r'(\d+)\s*$')[0], errors='coerce')
    df['ts'] = pd.to_datetime(df['timestamp'], errors='coerce')
    for col in PARAMS.values():
        df[col] = pd.to_numeric(df[col], errors='coerce')
        lo, hi = VALID[col]
        df.loc[~df[col].between(lo, hi), col] = np.nan
    df = df.dropna(subset=['sensor', 'ts']).drop_duplicates(['ts', 'sensor'])  # files can overlap
    df['sensor'] = df['sensor'].astype(int)
    return df.rename(columns={v: k for k, v in PARAMS.items()}).sort_values('ts')


def load_ai(folder):
    df = read_folder(folder)
    df['ts'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['sensor'] = pd.to_numeric(df['sensor'], errors='coerce')
    df = df.dropna(subset=['ts', 'sensor']).drop_duplicates(['ts', 'sensor'])
    df['sensor'] = df['sensor'].astype(int)
    return df.sort_values('ts')


UNITS = {'T': 'Temperature (°C)', 'H': 'Humidity (%)', 'Co2': 'CO2 (ppm)'}
YLIM = {'T': (20, 28), 'H': (0, 100), 'Co2': (0, 2000)}   # fixed y-axis ranges (--auto-y to zoom)
# surface / ink / series colours (validated reference palette, light mode)
SURFACE, INK, INK_2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
C_REAL, C_AI = '#2a78d6', '#eb6834'


def save_fig(fig, path, **kw):
    """savefig with a few retries: on Windows the write can fail briefly while the
    image is open in a viewer."""
    import time
    for attempt in range(5):
        try:
            fig.savefig(path, dpi=150, **kw)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1)


def plot_timeseries(ai, real, last, sensor, out_dir, tol_min, auto_y=False, key_ids=()):
    """Value-vs-time of the last `last` predictions (per sensor) and the real readings
    over the same period. One figure per quantity (a panel per sensor), or - with
    `sensor` - one figure for that sensor with T, H and Co2 stacked.
    Key sensors (`key_ids`) are shown with their real readings only (no predictions),
    over the same period as the predictions."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    key_ids = [int(k) for k in key_ids]
    all_tail = ai.groupby('sensor').tail(last)          # latest predictions of every predicted sensor
    if all_tail.empty:
        sys.exit('No predictions in the AI log.')
    targets = [sensor] if sensor and sensor not in key_ids else ([] if sensor else sorted(all_tail['sensor'].unique()))
    tail = all_tail[all_tail['sensor'].isin(targets)]
    if sensor and sensor not in key_ids and tail.empty:
        sys.exit(f'No predictions for sensor {sensor} in the AI log.')
    pad = pd.Timedelta(minutes=tol_min)
    t0, t1 = all_tail.ts.min(), all_tail.ts.max()        # period shown for key sensors

    def draw(ax, s, p):
        is_key = s in key_ids
        a = tail[(tail.sensor == s)].dropna(subset=[p])
        if a.empty and not is_key:
            ax.set_visible(False)
            return
        lo, hi = (t0, t1) if is_key else (a.ts.min(), a.ts.max())
        r = real[(real.sensor == s) & real['ts'].between(lo - pad, hi + pad)].dropna(subset=[p])
        ax.set_xlim(lo - pad, hi + pad)                   # keeps the axis valid even with no real data
        if r.empty:
            ax.text(.5, .92, 'no real reading in this period', transform=ax.transAxes,
                    ha='center', va='top', fontsize=8, color=INK_2)
        ax.plot(r.ts, r[p], color=C_REAL, ls='none', marker='o', ms=4, label='Real')
        if not is_key:
            ax.plot(a.ts, a[p], color=C_AI, ls='none', marker='s', ms=4.5, label='AI')
        if not auto_y:
            ax.set_ylim(*YLIM[p])
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=.6)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'+chr(10)+'%H:%M'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))

    if sensor:
        fig, axes = plt.subplots(len(PARAMS), 1, figsize=(10, 8), sharex=False)
        for ax, p in zip(axes, PARAMS):
            draw(ax, sensor, p)
            ax.set_ylabel(UNITS[p], color=INK_2, fontsize=9)
        axes[0].set_title(f'Sensor {sensor} (key sensor, real only)' if sensor in key_ids else
                          f'Sensor {sensor}: AI prediction vs real (last {last} predictions)',
                          color=INK, loc='left', fontsize=11)
        axes[0].legend(frameon=False, ncol=2, loc='lower right', bbox_to_anchor=(1, 1.02),
                       fontsize=9, labelcolor=INK_2)
        fig.patch.set_facecolor(SURFACE)
        fig.tight_layout()
        path = os.path.join(out_dir, f'ai_timeseries_sensor{sensor}.png')
        save_fig(fig, path, facecolor=SURFACE)
        plt.close(fig)
        print(f'Saved {path}')
        return

    cols = 4
    # key sensors first (own rows, real only), then the predicted sensors
    keys = key_ids + [None] * (-len(key_ids) % cols)
    panels = keys + targets
    rows = -(-len(panels) // cols)
    for p in PARAMS:
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.8 * rows), squeeze=False)
        for ax in axes.ravel()[len(panels):]:
            ax.set_visible(False)
        for ax, s in zip(axes.ravel(), panels):
            if s is None:
                ax.set_visible(False)
                continue
            draw(ax, s, p)
            ax.set_title(f'Sensor {s} (key, real only)' if s in key_ids else f'Sensor {s}',
                         color=INK, loc='left', fontsize=10)
        axes[-1][0].legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 1.02), ncol=2,
                          fontsize=8, labelcolor=INK_2)
        fig.suptitle(f'{UNITS[p]}: AI prediction vs real (last {last} predictions per sensor)',
                     color=INK, x=0.01, ha='left', fontsize=12)
        fig.patch.set_facecolor(SURFACE)
        fig.tight_layout(rect=(0, 0, 1, .95))
        path = os.path.join(out_dir, f'ai_timeseries_{p}.png')
        save_fig(fig, path, facecolor=SURFACE)
        plt.close(fig)
        print(f'Saved {path}')


def main():
    ap = argparse.ArgumentParser(description='Compare logged AI predictions with real readings')
    ap.add_argument('--logs', default=os.path.join(SCRIPT_DIR, 'logs'))
    ap.add_argument('--ai-logs', default=os.path.join(SCRIPT_DIR, 'ai_logs'))
    ap.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'data', 'sensorPrediction'),
                    help='folder for the csv results and the png plots')
    ap.add_argument('--tolerance', type=float, default=5.0, help='max minutes between prediction and real reading')
    ap.add_argument('--since', default=None, help='only predictions at or after this time')
    ap.add_argument('--layout', default=os.path.join(SCRIPT_DIR, 'data', 'SensorInfoRaw.csv'),
                    help='SensorInfoRaw.csv (tells which sensors are key sensors)')
    ap.add_argument('--plot', action='store_true', help='predicted-vs-real scatter plot')
    ap.add_argument('--timeseries', action='store_true', help='value-vs-time plots (AI and real)')
    ap.add_argument('--last', type=int, default=100, help='number of latest predictions per sensor to plot')
    ap.add_argument('--sensor', type=int, default=None, help='time series for this sensor only')
    ap.add_argument('--no-key', action='store_true', help='time series: leave the key sensors out')
    ap.add_argument('--auto-y', action='store_true', help='scatter and time series: auto-scale the axes instead of the fixed ranges')
    args = ap.parse_args()

    real, ai = load_real(args.logs), load_ai(args.ai_logs)
    if args.since:
        ai = ai[ai['ts'] >= pd.Timestamp(args.since)]
    print(f'{len(ai)} predictions ({ai["ts"].min()} .. {ai["ts"].max()}), '
          f'{len(real)} real readings')

    pairs = []
    tol = pd.Timedelta(minutes=args.tolerance)
    for p in PARAMS:
        a = ai.dropna(subset=[p])[['ts', 'sensor', p]].rename(columns={p: 'pred'})
        r = real.dropna(subset=[p])[['ts', 'sensor', p]].rename(columns={p: 'real', 'ts': 'real_ts'})
        r['ts'] = r['real_ts']
        m = pd.merge_asof(a.sort_values('ts'), r.sort_values('ts'), on='ts', by='sensor',
                          direction='nearest', tolerance=tol)
        m = m.dropna(subset=['real'])
        m['param'] = p
        m['error'] = m['pred'] - m['real']
        pairs.append(m)
    pairs = pd.concat(pairs, ignore_index=True)
    if pairs.empty:
        sys.exit('No predictions could be matched to real readings '
                 '(real readings missing for that period, or tolerance too small).')

    g = pairs.groupby(['sensor', 'param'])['error']
    summary = pd.DataFrame({
        'n': g.size(),
        'mae': g.apply(lambda e: e.abs().mean()),
        'rmse': g.apply(lambda e: float(np.sqrt((e ** 2).mean()))),
        'bias': g.mean(),
    }).round(3).reset_index()

    os.makedirs(args.out, exist_ok=True)
    summary.to_csv(os.path.join(args.out, 'ai_comparison.csv'), index=False)
    out_pairs = pairs[['ts', 'sensor', 'param', 'pred', 'real', 'real_ts', 'error']].copy()
    out_pairs[['pred', 'real', 'error']] = out_pairs[['pred', 'real', 'error']].round(3)
    out_pairs.to_csv(os.path.join(args.out, 'ai_comparison_pairs.csv'), index=False)

    print(f'\nMatched {len(pairs)} prediction/real pairs (tolerance {args.tolerance:g} min)\n')
    print('Overall (all predicted sensors):')
    for p, grp in pairs.groupby('param'):
        print(f'  {p:3s}  n={len(grp):5d}  MAE {grp.error.abs().mean():7.3f}  '
              f'RMSE {np.sqrt((grp.error ** 2).mean()):7.3f}  bias {grp.error.mean():+7.3f}')
    print('\nPer sensor (MAE):')
    print(summary.pivot(index='sensor', columns='param', values='mae')[list(PARAMS)].to_string())
    print(f'\nSaved ai_comparison.csv and ai_comparison_pairs.csv to {args.out}')

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, p in zip(axes, PARAMS):
            d = pairs[pairs.param == p]
            for s, grp in d.groupby('sensor'):
                ax.scatter(grp.real, grp.pred, s=8, alpha=.6, label=str(s))
            if args.auto_y:
                lim = [min(d.real.min(), d.pred.min()), max(d.real.max(), d.pred.max())]
            else:
                lim = list(YLIM[p])                       # same fixed ranges as the time series
            ax.plot(lim, lim, 'k--', lw=1)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_xlabel(f'real {p}')
            ax.set_ylabel(f'predicted {p}')
            ax.set_title(f'{p}  (MAE {d.error.abs().mean():.2f})')
        axes[0].legend(title='sensor', fontsize=7, ncol=2)
        fig.tight_layout()
        os.makedirs(args.out, exist_ok=True)
        png = os.path.join(args.out, 'ai_comparison.png')
        save_fig(fig, png)
        print(f'Saved {png}')

    if args.timeseries:
        os.makedirs(args.out, exist_ok=True)
        key_ids = []
        if not args.no_key and os.path.isfile(args.layout):
            info = pd.read_csv(args.layout, skipinitialspace=True)
            if 'key' in info.columns:
                key_ids = sorted(info.loc[info['key'] == 1, 'Sensor'].astype(int))
        plot_timeseries(ai, real, args.last, args.sensor, args.out, args.tolerance, args.auto_y, key_ids)


if __name__ == '__main__':
    main()
