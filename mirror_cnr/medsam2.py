"""Frozen MedSAM2 as a box-promptable 2D segmenter (as in the paper: checkpoint MedSAM2_latest.pt, config
sam2.1_hiera_t512.yaml, brain window 40/80 HU replicated to three channels, one mask per box)."""
import sys
from pathlib import Path

import numpy as np


class MedSAM2Segmenter:
    def __init__(self, medsam2_repo, checkpoint=None, config='configs/sam2.1_hiera_t512.yaml', device='cuda'):
        sys.path.insert(0, str(Path(medsam2_repo).resolve()))
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.torch = torch
        checkpoint = checkpoint or str(Path(medsam2_repo) / 'checkpoints' / 'MedSAM2_latest.pt')
        self.predictor = SAM2ImagePredictor(build_sam2(config, str(checkpoint), device=device))
        self.shape = None

    def set_slice(self, hu):
        x = np.clip(hu / 80.0, 0, 1)                      # window level 40, width 80
        rgb = np.repeat((x * 255).astype(np.uint8)[..., None], 3, -1)
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)
        self.shape = hu.shape

    def __call__(self, boxes):
        """One boolean mask per box [x0, y0, x1, y1]; boxes narrower than one pixel give an empty mask."""
        out = [None] * len(boxes)
        valid = []
        for i, b in enumerate(boxes):
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                out[i] = np.zeros(self.shape, bool)
            else:
                valid.append(i)
        if valid:
            with self.torch.inference_mode():
                mk, _, _ = self.predictor.predict(box=np.array([boxes[i] for i in valid], np.float32),
                                                  multimask_output=False)
            mk = np.asarray(mk)
            if mk.ndim == 3:
                mk = mk[None]
            for j, i in enumerate(valid):
                out[i] = mk[j, 0] > 0
        return out
