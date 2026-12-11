"""
plot_sensor_map.py

Floor map with the position of every sensor in data/SensorInfoRaw.csv.
The room outline is taken from the extent of the CFD nodes (data/CFD1_data.csv).
Key sensors are highlighted.

Output: data/sensor_map.png

Usage:
    python trainingScripts/plot_sensor_map.py [--key 7,16,17,21] [--out FILE]

--key  show these sensors as the key sensors instead of the key column of SensorInfoRaw.csv
"""
import argparse
import os
import time

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # W44C/
os.chdir(SCRIPT_DIR)  # always run with the W44C folder as working directory

SURFACE, INK, INK_2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
C_KEY, C_OTHER = '#eb6834', '#2a78d6'


def main():
    ap = argparse.ArgumentParser(description='Floor map of the sensors')
    ap.add_argument('--sensors', default=os.path.join(SCRIPT_DIR, 'data', 'SensorInfoRaw.csv'))
    ap.add_argument('--cfd', default=os.path.join(SCRIPT_DIR, 'data', 'CFD1_data.csv'))
    ap.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'data', 'sensor_map.png'))
    ap.add_argument('--key', default=None, help='comma separated key sensors, e.g. 7,16,17,21')
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    info = pd.read_csv(args.sensors, skipinitialspace=True)
    info['Sensor'] = info['Sensor'].astype(int)
    if args.key:
        keys = {int(k) for k in args.key.split(',')}
    else:
        keys = set(info.loc[info['key'] == 1, 'Sensor'])
    cfd = pd.read_csv(args.cfd, skipinitialspace=True, usecols=['x-coordinate', 'y-coordinate'])
    x0, x1 = cfd['x-coordinate'].min(), cfd['x-coordinate'].max()
    y0, y1 = cfd['y-coordinate'].min(), cfd['y-coordinate'].max()

    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK_2, lw=1.5))
    for is_key, color, marker, size, label in [(False, C_OTHER, 'o', 150, 'other sensor'),
                                               (True, C_KEY, 's', 190, 'key sensor')]:
        d = info[info['Sensor'].isin(keys) == is_key]
        ax.scatter(d['x-coordinate'], d['y-coordinate'], s=size, c=color, marker=marker,
                   edgecolors=SURFACE, linewidths=1.5, zorder=3, label=f'{label} ({len(d)})')
        for _, r in d.iterrows():
            ax.annotate(str(r.Sensor), (r['x-coordinate'], r['y-coordinate']), xytext=(0, 14),
                        textcoords='offset points', ha='center', fontsize=10, color=INK, fontweight='bold')
    ax.set_xlim(x0 - .4, x1 + .4)
    ax.set_ylim(y0 - .4, y1 + .6)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)', color=INK_2)
    ax.set_ylabel('y (m)', color=INK_2)
    ax.set_title(f'Sensor positions (key sensors: {", ".join(map(str, sorted(keys)))})',
                 loc='left', color=INK, fontsize=12)
    ax.set_facecolor(SURFACE)
    fig.patch.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=.6)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=INK_2)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, labelcolor=INK_2)
    fig.tight_layout()
    for attempt in range(5):                       # the write can fail briefly while the image is open
        try:
            fig.savefig(args.out, dpi=150, facecolor=SURFACE)
            break
        except OSError:
            time.sleep(1)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
