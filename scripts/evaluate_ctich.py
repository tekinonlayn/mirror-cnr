#!/usr/bin/env python3
"""Recompute the preregistered PhysioNet CT-ICH metrics from a licensed copy of the data.

CT-ICH is credentialed-access data (PhysioNet Restricted Health Data License 1.5.0). This repository therefore shares
no CT-ICH labels and nothing derived from them: results/ctich_scores.csv.gz holds only the Mirror-CNR score of every
slice. Users with access rebuild the preregistered evaluation set with prepare_ctich.py and score it here.

  python scripts/prepare_ctich.py /path/to/ct-ich-1.3.1 --out ctich_slices
  python scripts/evaluate_ctich.py ctich_slices --scores results/ctich_scores.csv.gz

Slice AUROC (lesion against normal slices) and the Rose operating points come from the shared scores. Dice needs the
selected masks, which are not shared; recompute them and pass the folder:

  python scripts/run_mirror_cnr.py --medsam2-repo ../MedSAM2 --type hemorrhage --out ctich.jsonl \\
      --save-masks ctich_masks ctich_slices/*.npz
  python scripts/evaluate_ctich.py ctich_slices --scores results/ctich_scores.csv.gz --pred-masks ctich_masks

As preregistered, slices whose brain mask has fewer than 2,000 pixels (MIN_BRAIN) are excluded from the analysis;
in CT-ICH v1.3.1 this removes one lesion slice. A slice without a selected mask counts as Dice 0. Intervals are 95%
patient-cluster bootstrap intervals (2,000 resamples, seed 2026).
"""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mirror_cnr import MIN_BRAIN, ROSE, dice  # noqa: E402
from mirror_cnr.stats import auroc, cluster_bootstrap, operating_point  # noqa: E402


def read_scores(path):
    """(patient, slice number) -> score; slices that were not processed or had no candidate get -inf."""
    out = {}
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            v = r['score_mirror_cnr']
            out[(r['patient'], int(r['slice']))] = float(v) if v not in ('', 'None') else -np.inf
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('slices', help='output folder of prepare_ctich.py (slices.jsonl and .npz files)')
    ap.add_argument('--scores', default=str(Path(__file__).resolve().parent.parent / 'results/ctich_scores.csv.gz'))
    ap.add_argument('--pred-masks', default=None, help='folder of selected masks (.npy) from run_mirror_cnr.py')
    a = ap.parse_args()
    folder = Path(a.slices)
    rows = [json.loads(s) for s in open(folder / 'slices.jsonl', encoding='utf-8')]
    excluded = [r['slice'] for r in rows if r['brain_pixels'] < MIN_BRAIN]
    rows = [r for r in rows if r['brain_pixels'] >= MIN_BRAIN]
    scores = read_scores(a.scores)
    s = np.array([scores[(r['patient'], int(r['slice'].split('-')[1]))] for r in rows])
    y = np.array([r['role'] == 'lesion' for r in rows])
    g = np.array([r['patient'] for r in rows])
    res = dict(lesion_slices=int(y.sum()), normal_slices=int((~y).sum()), patients=len(set(g)),
               excluded_small_brain=excluded)
    res['auroc'] = auroc(s, y)
    res['auroc_ci95'] = cluster_bootstrap(lambda i: auroc(s[i], y[i]), g)
    for t in ROSE:
        res[f'rose_{t:g}'] = operating_point(s >= t, y)
    if a.pred_masks:
        les = [r for r in rows if r['role'] == 'lesion']
        d = []
        for r in les:
            gt = np.load(folder / f"{r['slice']}.npz")['mask']
            p = Path(a.pred_masks) / f"{r['slice']}.npy"
            pred = np.load(p) if p.exists() else np.zeros_like(gt)
            d.append(dice(pred, gt))
        d, gl = np.array(d), np.array([r['patient'] for r in les])
        res['dice_mean'] = float(d.mean())
        res['dice_ci95'] = cluster_bootstrap(lambda i: float(d[i].mean()), gl)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
