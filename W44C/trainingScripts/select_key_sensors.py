"""
select_key_sensors.py

Experiment (does NOT touch data/models/ or SensorInfo*.csv): which sensors should be
the KEY sensors?  Every combination of k sensors (k = 2..6) out of the sensors listed in
data/SensorInfoRaw.csv is tried: the key sensors' readings are used to predict all the
other sensors, and the combination is scored on how well it does.

Method
  * data     : trainingData/*.csv, 5-minute bins, key readings carried forward for up to
               2 bins (10 min), same as in live use.
  * model    : ridge regression (closed form, fast), inputs = T and H of the key sensors.
               CO2 is left out: it is uncorrelated noise between sensors, so it cannot
               guide the choice (and is not predictable from the key sensors).
  * scoring  : blocked cross-validation. The time line is cut into --folds consecutive
               blocks; each block is predicted by a model trained on the other blocks.
  * score    : for every sensor and quantity (T, H) the error is divided by that
               sensor's natural spread (std), so T and H are comparable
               (0 = perfect, 1 = no better than predicting the sensor's average).
               The score is the average over ALL sensors, with the key sensors counting
               as 0 (they are measured directly). Lower is better.
               A target that cannot be evaluated (too few rows) counts as 1.
  * also     : mean absolute error in real units (T in degC, H in %) over the
               non-key sensors, the share of time bins in which all key sensors report
               (coverage), and the spread of the score between folds (stability).

Output (data/experiments/):
    key_sensor_ranking.csv      every combination, ranked within each k
    key_sensor_count.png        best score versus number of key sensors

Usage:
    python trainingScripts/select_key_sensors.py [--data trainingData] [--kmin 2] [--kmax 6] [--folds 5]
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from train_sensor_model import build_table, load_log

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # W44C/
os.chdir(SCRIPT_DIR)  # always run with the W44C folder as working directory

BIN = '5min'
FFILL_BINS = 2
QTY = ['T', 'H']              # quantities used for the choice
MIN_TRAIN, MIN_TEST = 150, 15  # rows needed to train / evaluate a fold
ALPHA = 1.0
CURRENT_KEY = (5, 7, 9, 11)


def ridge_predict(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Z = (Xtr - mu) / sd
    ym = ytr.mean()
    w = np.linalg.solve(Z.T @ Z + ALPHA * np.eye(Z.shape[1]), Z.T @ (ytr - ym))
    return ((Xte - mu) / sd) @ w + ym


def eval_combo(C, ids, feat, raw, fold, std, folds):
    """Score one combination C of key sensors (see the module docstring)."""
    X = np.column_stack([feat[(s, q)] for s in C for q in QTY])
    ok = np.isfinite(X).all(axis=1)
    idx = np.flatnonzero(ok)
    X, fold_ok = X[idx], fold[idx]
    fold_err = np.zeros(folds)                      # sum of normalised errors per fold (non-key targets)
    abs_sum = {q: 0.0 for q in QTY}
    abs_cnt = {q: 0 for q in QTY}
    for s in (t for t in ids if t not in C):
        for q in QTY:
            y = raw[(s, q)][idx]
            valid = np.isfinite(y)
            for f in range(folds):
                tr = valid & (fold_ok != f)
                te = valid & (fold_ok == f)
                if tr.sum() < MIN_TRAIN or te.sum() < MIN_TEST:
                    fold_err[f] += 1.0              # cannot be evaluated: counts as "no better than the mean"
                    continue
                err = np.abs(ridge_predict(X[tr], y[tr], X[te]) - y[te])
                fold_err[f] += err.mean() / std[(s, q)]
                abs_sum[q] += err.sum()
                abs_cnt[q] += int(te.sum())
    score_f = fold_err / (len(ids) * len(QTY))
    return {
        'k': len(C), 'sensors': ','.join(map(str, C)),
        'score': score_f.mean(), 'score_fold_std': score_f.std(),
        'mae_T': abs_sum['T'] / max(abs_cnt['T'], 1), 'mae_H': abs_sum['H'] / max(abs_cnt['H'], 1),
        'coverage_pct': 100 * ok.mean(), 'rows': int(ok.sum()),
    }


def main():
    ap = argparse.ArgumentParser(description='Search for the best key sensors')
    ap.add_argument('--data', default=os.path.join(SCRIPT_DIR, 'trainingData'))
    ap.add_argument('--sensors', default=os.path.join(SCRIPT_DIR, 'data', 'SensorInfoRaw.csv'))
    ap.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'data', 'experiments'))
    ap.add_argument('--kmin', type=int, default=2)
    ap.add_argument('--kmax', type=int, default=6)
    ap.add_argument('--folds', type=int, default=5)
    args = ap.parse_args()

    info = pd.read_csv(args.sensors, skipinitialspace=True)
    ids = sorted(info['Sensor'].dropna().astype(int))
    table = build_table(load_log(args.data), BIN)
    full = table.reindex(pd.date_range(table.index.min(), table.index.max(), freq=BIN))
    n = len(full)
    miss = [f'{q}_{s}' for s in ids for q in QTY if f'{q}_{s}' not in full.columns]
    if miss:
        sys.exit(f'ERROR: no data for {miss}')

    # arrays: raw (truth), feat (carried forward, used as key inputs)
    raw = {(s, q): full[f'{q}_{s}'].to_numpy(float) for s in ids for q in QTY}
    feat = {(s, q): full[f'{q}_{s}'].ffill(limit=FFILL_BINS).to_numpy(float) for s in ids for q in QTY}
    fold = np.minimum(((full.index - full.index[0]) / (full.index[-1] - full.index[0]) * args.folds)
                      .astype(int), args.folds - 1)
    std = {sq: np.nanstd(v) for sq, v in raw.items()}
    nS = len(ids)

    print(f'{nS} sensors {ids}; {n} time bins ({full.index[0]:%d %b} .. {full.index[-1]:%d %b}); {args.folds} folds')
    print('share of bins with a reading, per sensor: ' +
          ', '.join(f'{s}:{100 * np.isfinite(raw[(s, "T")]).mean():.0f}%' for s in ids) + '\n')

    rows, t0 = [], time.time()
    for k in range(args.kmin, args.kmax + 1):
        combos = list(itertools.combinations(ids, k))
        # combinations are independent, so they are evaluated in parallel
        out = Parallel(n_jobs=-1, batch_size=8)(
            delayed(eval_combo)(C, ids, feat, raw, fold, std, args.folds) for C in combos)
        rows.extend(out)
        print(f'  k={k}: {len(combos)} combinations done ({time.time() - t0:.0f}s)', flush=True)

    res = pd.DataFrame(rows)
    res['rank'] = res.groupby('k')['score'].rank(method='first').astype(int)
    res = res.sort_values(['k', 'rank']).round({'score': 4, 'score_fold_std': 4, 'mae_T': 3, 'mae_H': 3, 'coverage_pct': 1})
    os.makedirs(args.out, exist_ok=True)
    csv = os.path.join(args.out, 'key_sensor_ranking.csv')
    res.to_csv(csv, index=False)

    cur = ','.join(map(str, CURRENT_KEY))
    print('\nscore = normalised error over all sensors (0 perfect, 1 = predicting each sensor average)\n')
    for k in range(args.kmin, args.kmax + 1):
        d = res[res.k == k]
        print(f'=== k = {k}  ({len(d)} combinations)')
        print(d.head(8)[['rank', 'sensors', 'score', 'score_fold_std', 'mae_T', 'mae_H', 'coverage_pct']].to_string(index=False))
        mine = d[d.sensors == cur]
        if len(mine):
            m = mine.iloc[0]
            print(f'  current key set {cur}: rank {int(m["rank"])} of {len(d)}, score {m.score:.4f}, '
                  f'MAE T {m.mae_T:.3f}, H {m.mae_H:.3f}')
        print()

    # best score versus number of key sensors
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    best = res[res['rank'] == 1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(best.k, best.score, color='#2a78d6', lw=2, marker='o', ms=7, label='best combination')
    for _, r in best.iterrows():
        ax.annotate(r.sensors, (r.k, r.score), textcoords='offset points', xytext=(0, 9),
                    ha='center', fontsize=8, color='#52514e')
    mine = res[res.sensors == cur]
    if len(mine):
        ax.scatter(mine.k, mine.score, color='#eb6834', marker='s', s=60, zorder=5,
                   label=f'current key set ({cur})')
    ax.set_xlabel('number of key sensors', color='#52514e')
    ax.set_ylabel('normalised error (lower is better)', color='#52514e')
    ax.set_title('Prediction error vs number of key sensors (T and H)', loc='left', color='#0b0b0b', fontsize=11)
    ax.set_xticks(sorted(res.k.unique()))
    ax.set_ylim(bottom=0)
    ax.set_facecolor('#fcfcfb')
    fig.patch.set_facecolor('#fcfcfb')
    ax.grid(True, color='#e4e3df', lw=.6)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#e4e3df')
    ax.tick_params(colors='#52514e')
    ax.legend(frameon=False, labelcolor='#52514e')
    fig.tight_layout()
    png = os.path.join(args.out, 'key_sensor_count.png')
    for attempt in range(5):
        try:
            fig.savefig(png, dpi=150, facecolor='#fcfcfb')
            break
        except OSError:
            time.sleep(1)
    print(f'Saved {csv}\nSaved {png}')


if __name__ == '__main__':
    main()
