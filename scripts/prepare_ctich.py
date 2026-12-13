#!/usr/bin/env python3
"""Preregistered slice selection for PhysioNet CT-ICH v1.3.1 (credentialed access; data are not redistributed).

Rule (fixed before any method run):
  - every slice is read from NIfTI in HU (radiological display);
  - lesion slice: the hemorrhage mask has a connected component (8-connected) of >= 30 pixels, after merging
    component boxes closer than 8 pixels;
  - normal slice: empty mask and brain mask >= 2000 pixels; at most 10 normal slices per patient, drawn with
    random.Random(2032) over patients in ascending order and slices in order;
  - slices whose mask has only components < 30 pixels are neither lesion nor normal.
Writes slices.jsonl and one .npz per slice (arrays hu int16, mask bool, px float32) into --out.

  python scripts/prepare_ctich.py /path/to/ct-ich-1.3.1 --out ctich_slices
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mirror_cnr import brain_mask, read_nifti_slices  # noqa: E402

SUBTYPES = {'Intraparenchymal': 'IPH', 'Intraventricular': 'IVH', 'Subarachnoid': 'SAH', 'Subdural': 'SDH',
            'Epidural': 'EDH'}


def component_boxes(mask, min_pixels=30, merge_px=8):
    """8-connected components -> boxes [x0, y0, x1, y1] of components with >= min_pixels; boxes closer than
    merge_px are merged (fragmented single lesion)."""
    m = np.asarray(mask, bool)
    h, w = m.shape
    lab = np.zeros((h, w), np.int32)
    boxes, n = [], 0
    ys, xs = np.nonzero(m)
    for y, x in zip(ys, xs):
        if lab[y, x]:
            continue
        n += 1
        stack = [(y, x)]
        lab[y, x] = n
        cnt, ya, yb, xa, xb = 0, y, y, x, x
        while stack:
            cy, cx = stack.pop()
            cnt += 1
            ya, yb, xa, xb = min(ya, cy), max(yb, cy), min(xa, cx), max(xb, cx)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = n
                        stack.append((ny, nx))
        if cnt >= min_pixels:
            boxes.append([float(xa), float(ya), float(xb + 1), float(yb + 1)])
    changed = merge_px > 0
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if (a[0] - merge_px <= b[2] and b[0] - merge_px <= a[2] and
                        a[1] - merge_px <= b[3] and b[1] - merge_px <= a[3]):
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', help='folder with ct_scans/, masks/ and hemorrhage_diagnosis_raw_ct.csv')
    ap.add_argument('--out', default='ctich_slices')
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    with open(root / 'hemorrhage_diagnosis_raw_ct.csv', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            table.setdefault(int(r['PatientNumber']), {})[int(r['SliceNumber'])] = r
    patients = sorted(int(p.stem) for p in (root / 'ct_scans').glob('*.nii'))
    rng = random.Random(2032)
    rows = []
    for pid in patients:
        ct, px = read_nifti_slices(root / f'ct_scans/{pid:03d}.nii')
        mk, _ = read_nifti_slices(root / f'masks/{pid:03d}.nii')
        normals = []
        for z, (hu, m) in enumerate(zip(ct, mk)):
            m = m > 0
            hu = np.rint(hu).astype(np.int16)
            sid = f'{pid:03d}-{z + 1:02d}'
            np.savez_compressed(out / f'{sid}.npz', hu=hu, mask=m, px=np.float32(px))
            nb = int(brain_mask(hu.astype(np.float32)).sum())
            r = table[pid][z + 1]
            subtypes = [k for c, k in SUBTYPES.items() if r[c].strip() == '1']
            boxes = component_boxes(m) if m.any() else []
            if boxes:
                rows.append(dict(slice=sid, patient=f'{pid:03d}', role='lesion', subtypes=subtypes, boxes=boxes,
                                 brain_pixels=nb))
            elif not m.any() and nb >= 2000:
                normals.append((z, nb))
        chosen = sorted(rng.sample(normals, 10)) if len(normals) > 10 else normals
        for z, nb in chosen:
            rows.append(dict(slice=f'{pid:03d}-{z + 1:02d}', patient=f'{pid:03d}', role='normal', subtypes=[],
                             boxes=[], brain_pixels=nb))
        print(f'{pid:03d}: {len(ct)} slices', flush=True)
    with open(out / 'slices.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(sum(r['role'] == 'lesion' for r in rows), 'lesion slices,', sum(r['role'] == 'normal' for r in rows),
          'normal slices')


if __name__ == '__main__':
    main()
