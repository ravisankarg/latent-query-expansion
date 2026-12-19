"""Generate the main-test forest plot from the aggregate CSV. Requires Matplotlib."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'data' / 'round-05'


def plot(folder, preview):
    with (folder / 'results.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['sample'] == 'main' and
                r['method'] not in {'MiniLM', 'DIFF', 'Rocchio'}]
    rows.sort(key=lambda r: -float(r['dR_pp']))
    plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'round5', 'font.family': 'DejaVu Sans'})
    fig = plt.figure(figsize=(11, 7.95), facecolor='#fafbf9')
    ax = fig.add_axes([.035, .092, .93, .76])
    ax.set(xlim=(-7.4, 24.5), ylim=(-1.35, len(rows)+1.15))
    ax.axis('off')
    ink, grey, pale = '#102e37', '#48606a', '#dce4e3'
    teal, alert = '#00624f', '#a13924'
    fig.text(.035, .936, 'Which methods cleared all three thresholds?', weight='bold', fontsize=20, color=ink)
    fig.text(.035, .892, 'Main test   /   2,029 queries   /   Changes versus DIFF at rank 15, in percentage points',
             fontsize=12, color=grey)

    def label(x, y, text, color=ink, size=11, align='left', weight='normal'):
        ax.text(x, y, text, color=color, ha=align, va='center', fontsize=size, weight=weight)

    head = len(rows) + .64
    label(-7.25, head, 'Method', weight='bold')
    label(5.9, head, 'Recall change and 95% interval', align='center', weight='bold')
    for x, name in [(15.35, 'Δ Recall'), (19.75, 'Δ Precision'), (24.1, 'Losses')]:
        label(x, head, name, align='right', weight='bold')
    for x, name in [(15.35, '> +5.00'), (19.75, '≥ 0.00'), (24.1, '≤ 20')]:
        label(x, head-.61, name, color=grey, align='right', size=10)
    for i, row in enumerate(rows):
        y = len(rows) - 1 - i
        yes = row['goal'] == 'True'
        if yes:
            ax.axhspan(y-.48, y+.48, color='#ceeee0', lw=0)
    for x in [0, 5, 10]:
        c = teal if x == 5 else grey
        ax.vlines(x, -.48, len(rows)-.5, color=c if x==5 else pale,
                  linestyle=(0, (3, 3)) if x == 5 else 'solid', lw=1.2)
        label(x, -.96, '+5 target' if x==5 else ('0' if not x else '+10'), c, 10, 'center')
    for i, row in enumerate(rows):
        y = len(rows) - 1 - i
        yes = row['goal'] == 'True'
        color, weight = (teal, 'bold') if yes else (ink, 'normal')
        label(-7.25, y, row['method'], color, weight=weight)
        lo, r, hi = [float(row[k]) for k in ('recall_low', 'dR_pp', 'recall_high')]
        ax.hlines(y, lo, hi, color=teal if yes else '#829299', lw=2.35 if yes else 1.7)
        ax.scatter(r, y, marker='D' if yes else 'o', color=color, s=58 if yes else 30, linewidths=0, zorder=3)
        p, loss = float(row['dP_pp']), int(row['losses'])
        label(15.35, y, f'{r:+.3f}', color if r>5 else alert, 11, 'right', weight)
        label(19.75, y, f'{p:+.3f}', color if p>=0 else alert, 11, 'right', weight)
        label(24.1, y, str(loss), color if loss<=20 else alert, 11, 'right', weight)
    fig.text(.035, .043, 'A loss means fewer judged hits for one query. Intervals use 20,000 paired resamples within corpora.',
             fontsize=10.5, color=grey)
    fig.savefig(folder/'comparison.svg', metadata={'Date': None, 'Title': 'Main test gains and query losses'})
    if preview:
        fig.savefig(preview, dpi=104)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path, default=OUT, nargs='?')
    ap.add_argument('--preview', type=Path)
    args = ap.parse_args()
    plot(args.folder, args.preview)
