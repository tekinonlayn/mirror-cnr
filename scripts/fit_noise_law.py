#!/usr/bin/env python3
"""Fit the noise-area law from raw candidate contrasts (CSV columns n, ring_contrast, mirror_contrast).

The frozen law in noise_law.json was fitted on 107,803 candidate masks from 550 TEKNOFEST-2021 development slices
(an exhaustive grid of boxes at four scales, each segmented by MedSAM2); data/noise_law_candidates.csv.gz holds
those raw contrasts, so this script reproduces it:
  python scripts/fit_noise_law.py data/noise_law_candidates.csv.gz --out noise_law_refit.json
No lesion label, and no information about which slices contain a lesion, enters the fit.
"""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mirror_cnr import fit_noise_law  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--out', default='noise_law_refit.json')
    a = ap.parse_args()
    op = gzip.open if a.csv.endswith('.gz') else open
    n, c1, c2 = [], [], []
    with op(a.csv, 'rt', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            n.append(float(r['n']))
            c1.append(float(r['ring_contrast']) if r['ring_contrast'] else float('nan'))
            c2.append(float(r['mirror_contrast']) if r['mirror_contrast'] else float('nan'))
    law = fit_noise_law(n, c1, c2)
    Path(a.out).write_text(json.dumps(law, indent=1), encoding='utf-8')
    for k in ('C1_ham', 'C2_ham'):
        import math
        print(k, 'tau(n) = %.1f * n^%.3f' % (math.exp(law[k]['log_a']), law[k]['beta']), 'from', law[k]['n_candidates'])


if __name__ == '__main__':
    main()
