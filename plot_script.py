#!/usr/bin/env python3
"""
plot.py - Boxplots of execution time vs process count
Input:  timing.txt
Output: plot.pdf 

Usage:  python3 plot.py timing.txt
"""

import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend
from collections import defaultdict
import numpy as np

def load_timing(fname):
    data = defaultdict(list)
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            # skip separator lines like ***P=32 nx=120***
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                nx   = int(parts[0])
                P    = int(parts[1])
                time = float(parts[3])
                data[(nx, P)].append(time)
            except ValueError:
                continue
    return data

def make_figure(data, nx, pdf):
    P_vals = [32, 48, 64, 96]
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

    box_data = [data.get((nx, P), []) for P in P_vals]

    # y-axis limits: just above/below data range
    all_vals = [v for d in box_data for v in d]
    ymin = min(all_vals)
    ymax = max(all_vals)
    margin = (ymax - ymin) * 0.5
    if margin < 0.01:
        margin = ymin * 0.02   # at least 2% of value

    fig, ax = plt.subplots(figsize=(7, 5))

    bp = ax.boxplot(box_data,
                    labels=[str(p) for p in P_vals],
                    patch_artist=True,
                    widths=0.5,
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1.5),
                    capprops=dict(linewidth=1.5),
                    flierprops=dict(marker='o', markersize=5,
                                   markerfacecolor='gray'))

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_title(f'nx = ny = nz = {nx}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Number of Processes (P)', fontsize=11)
    ax.set_ylabel('Time (seconds)', fontsize=11)
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    ax.tick_params(axis='both', labelsize=10)

    # annotate median values above each box
    for i, vals in enumerate(box_data):
        if vals:
            med = np.median(vals)
            ax.text(i+1, ymax + margin*0.6, f'{med:.3f}s',
                    ha='center', va='bottom', fontsize=8, color='#333333')

    plt.tight_layout()
    fig.savefig(f'plot_nx{nx}.jpg', dpi=150, bbox_inches='tight')
    print(f"Saved: plot_nx{nx}.jpg")
    pdf.savefig(fig)
    plt.close(fig)

if __name__ == '__main__':
    fname = sys.argv[1] if len(sys.argv) > 1 else 'timing.txt'
    data  = load_timing(fname)
    if not data:
        print(f"No valid data in {fname}.")
        sys.exit(1)

    with pdf_backend.PdfPages('plot.pdf') as pdf:
        make_figure(data, 120, pdf)
        make_figure(data, 240, pdf)

    print("Saved: plot.pdf  (2 pages)")