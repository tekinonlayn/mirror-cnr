"""Mirror-CNR: label-free, training-free localization of intracranial hemorrhage on non-contrast head CT."""
from .core import (SIGN, ROSE, MIN_BRAIN, brain_mask, midline, mirror_difference, contrasts, cnr, fit_noise_law,
                   mirror_cnr, dice, bbox)
from .io import read_dicom_hu, read_nifti_slices, load_noise_law

__version__ = '1.0.0'
