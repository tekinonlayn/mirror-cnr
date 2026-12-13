#!/usr/bin/env python3
"""Run Mirror-CNR on DICOM slices, NIfTI volumes or .npz slices (arrays `hu` and `px`).

Examples:
  python scripts/run_mirror_cnr.py --medsam2-repo ../MedSAM2 --type hemorrhage --out results.jsonl scan.nii.gz
  python scripts/run_mirror_cnr.py --medsam2-repo ../MedSAM2 --type ischemia --save-masks masks/ slice001.dcm
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mirror_cnr import load_noise_law, mirror_cnr, read_dicom_hu, read_nifti_slices  # noqa: E402
from mirror_cnr.core import ROSE  # noqa: E402
from mirror_cnr.medsam2 import MedSAM2Segmenter  # noqa: E402


def slices(path):
    p = Path(path)
    if p.suffix == '.npz':
        z = np.load(p)
        yield p.stem, z['hu'].astype(np.float32), float(z['px'])
    elif p.name.endswith('.nii') or p.name.endswith('.nii.gz'):
        vol, px = read_nifti_slices(p)
        for k, hu in enumerate(vol, 1):
            yield f'{p.name}:{k}', hu, px
    else:
        hu, px = read_dicom_hu(p)
        yield p.stem, hu, px


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--type', choices=['hemorrhage', 'ischemia'], default='hemorrhage')
    ap.add_argument('--medsam2-repo', required=True)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--noise-law', default=None)
    ap.add_argument('--out', default='results.jsonl')
    ap.add_argument('--save-masks', default=None, help='folder for selected masks (.npy)')
    a = ap.parse_args()
    law = load_noise_law(a.noise_law)
    seg = MedSAM2Segmenter(a.medsam2_repo, a.checkpoint, device=a.device)
    if a.save_masks:
        Path(a.save_masks).mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        for path in a.inputs:
            for sid, hu, px in slices(path):
                seg.set_slice(hu)
                r = mirror_cnr(hu, px, a.type, seg, law)
                rec = dict(slice=sid, status=r['status'], score=None if not math.isfinite(r['score']) else r['score'],
                           box=r['box'], sigma=r['sigma'], threshold=r['threshold'],
                           rose3=bool(math.isfinite(r['score']) and r['score'] >= ROSE[0]),
                           rose5=bool(math.isfinite(r['score']) and r['score'] >= ROSE[1]),
                           mask_pixels=int(r['mask'].sum()), candidates=r['candidates'])
                f.write(json.dumps(rec) + '\n')
                if a.save_masks and r['mask'].any():
                    np.save(Path(a.save_masks) / (sid.replace(':', '_') + '.npy'), r['mask'])
                print(sid, rec['status'], rec['score'], rec['box'], flush=True)


if __name__ == '__main__':
    main()
