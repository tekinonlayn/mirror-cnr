"""Readers: DICOM slice and NIfTI volume to HU arrays; frozen noise-area law."""
import json
from pathlib import Path

import numpy as np


def _num(v):
    if v is None:
        return None
    try:
        return float(v)
    except TypeError:
        return float(v[0])


def read_dicom_hu(path):
    """DICOM slice -> (HU float32 array, pixel spacing in mm). Applies rescale slope/intercept; padding -> -1024."""
    import pydicom
    d = pydicom.dcmread(str(path))
    raw = d.pixel_array
    slope, intercept = _num(d.get('RescaleSlope')) or 1.0, _num(d.get('RescaleIntercept')) or 0.0
    hu = raw.astype(np.float32) * slope + intercept
    pad = d.get('PixelPaddingValue')
    if pad is not None:
        hu[raw == pad] = -1024.0
    if str(d.get('PhotometricInterpretation', '')) == 'MONOCHROME1':
        hu = hu.max() + hu.min() - hu
    sp = [float(x) for x in d.get('PixelSpacing', [])] or [0.45]
    return hu, sp[0]


def read_nifti_slices(path):
    """NIfTI volume -> list of axial slices (radiological display: patient right on image left, anterior up),
    bottom to top, plus the in-plane pixel spacing."""
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(str(path)))
    v = np.asarray(img.dataobj, dtype=np.float32)
    zoom = img.header.get_zooms()
    return [v[::-1, ::-1, k].T.copy() for k in range(v.shape[2])], float(zoom[0])


def load_noise_law(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent.parent / 'noise_law.json'
    return json.loads(path.read_text(encoding='utf-8'))
