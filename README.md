# Mirror-CNR

[![arXiv](https://img.shields.io/badge/arXiv-2612.20688-b31b1b.svg)](https://arxiv.org/abs/2612.20688)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25151912.svg)](https://doi.org/10.5281/zenodo.25151912)

Label-free localization of intracranial hemorrhage on non-contrast head CT with a frozen segmentation model.

Mirror-CNR proposes candidate boxes from a mirror-difference map about the estimated midline, segments each box with
a frozen promptable segmenter (MedSAM2), and keeps the candidate with the highest size-calibrated contrast-to-noise
ratio (CNR). The noise term is a noise-area law fitted once, without labels; the Rose criterion (CNR >= 3 or 5) gives
a detection threshold. Nothing is trained and no label from the target dataset is used.

![Mirror-CNR on a TEKNOFEST-2021 hemorrhage slice](docs/pipeline.png)

This package accompanies the paper by Seda Bayat Toksöz and Gültekin Işık (Iğdır University) that introduces
Mirror-CNR (arXiv:2612.20688).

- Code repository: https://github.com/tekinonlayn/mirror-cnr
- Archived release (Zenodo): https://doi.org/10.5281/zenodo.25151912
- Paper (preprint): https://arxiv.org/abs/2612.20688

## Main results (preregistered)

| Test set | Mirror-CNR Dice | Fixed half-brain box Dice | Mirror-CNR slice AUROC |
|---|---|---|---|
| TEKNOFEST-2021 test, hemorrhage (70 slices) | 0.764 | 0.440 | 0.936 |
| PhysioNet CT-ICH, hemorrhage (317 slices, 75 patients) | 0.361 | 0.156 | 0.783 |
| TEKNOFEST-2021 test, ischemia (65 slices) | 0.402 | 0.340 | 0.759 |

Ischemia results depend on lesion visibility (gains only where the lesion-mirror contrast is at least 7 HU); see the
paper for AISD, CPAISD and all comparators.

## Installation

```bash
pip install -r requirements.txt
git clone https://github.com/bowang-lab/MedSAM2 ../MedSAM2   # follow its installation instructions
# download MedSAM2_latest.pt into ../MedSAM2/checkpoints/ (see the MedSAM2 repository)
```

The paper used the checkpoint `MedSAM2_latest.pt` with the config `configs/sam2.1_hiera_t512.yaml`, the 2D image
predictor, one box per prompt and a brain window of 40/80 HU replicated to three channels.

## Usage

```bash
# a NIfTI volume (every axial slice), hemorrhage
python scripts/run_mirror_cnr.py --medsam2-repo ../MedSAM2 --type hemorrhage --out results.jsonl scan.nii.gz
# DICOM slices, ischemia, save the selected masks
python scripts/run_mirror_cnr.py --medsam2-repo ../MedSAM2 --type ischemia --save-masks masks/ *.dcm
```

From Python:

```python
from mirror_cnr import load_noise_law, mirror_cnr, read_dicom_hu
from mirror_cnr.medsam2 import MedSAM2Segmenter

law = load_noise_law()                      # frozen law (noise_law.json)
seg = MedSAM2Segmenter('../MedSAM2', device='cuda')
hu, px_mm = read_dicom_hu('slice.dcm')
seg.set_slice(hu)
r = mirror_cnr(hu, px_mm, 'hemorrhage', seg, law)
print(r['score'], r['box'], r['score'] >= 3)   # CNR, selected box, Rose decision
```

Each output record holds the slice CNR (`score`), the selected box and setting (`sigma`, `threshold`), the Rose
decisions at 3 and 5, and all candidates with their ring and mirror contrasts.

## Reproducing the paper

- `noise_law.json`: the frozen noise-area law, tau(n) = 106.9 n^-0.443 HU (ring contrast) and 147.3 n^-0.524 HU
  (mirror contrast).
- `data/noise_law_candidates.csv.gz`: the raw contrasts of the 107,803 development candidates the law was fitted on
  (550 TEKNOFEST-2021 training slices; no labels used). `python scripts/fit_noise_law.py
  data/noise_law_candidates.csv.gz` reproduces the law exactly.
- `results/per_slice.csv.gz`: per-slice outputs of the preregistered runs on TEKNOFEST-2021, AISD and CPAISD (scores
  and Dice of every arm; no images, masks or boxes).
- `results/ctich_scores.csv.gz`: the Mirror-CNR score and selected-mask size of all 2,814 CT-ICH slices. Nothing
  derived from the CT-ICH labels is included (see Data).
- `scripts/prepare_ctich.py`: the preregistered slice-selection rule for PhysioNet CT-ICH v1.3.1.
  `scripts/evaluate_ctich.py`: recomputes the CT-ICH slice AUROC and Rose operating points from the shared scores
  and a licensed copy of the data, and the Dice once the masks are recomputed (instructions in the script). Run on
  the authors' copy, it gives the paper's numbers: 317 lesion and 736 normal slices from 75 patients, AUROC 0.783 and
  Dice 0.361.
- `mirror_cnr/stats.py`: AUROC, operating-point metrics and the cluster bootstrap (2,000 resamples, seed 2026).

The package reproduces the original experiment code exactly on the same device. MedSAM2 can produce masks that differ
by one or two pixels between GPU and CPU, which changes CNR values in the third decimal place for a few slices.

The time-stamped preregistration protocol is available from the authors on request.

## Data

No image data, masks or boxes are included. The per-slice results are derived from:

- TEKNOFEST-2021 stroke CT dataset, Turkish Ministry of Health open data portal (Ministry attribution licence v1.0,
  based on CC BY 4.0).
- AISD (free for non-commercial research use, per its README).
- CPAISD (CC BY 4.0).
- PhysioNet CT-ICH v1.3.1 (Hssayeni et al.), credentialed access under the PhysioNet Restricted Health Data License
  1.5.0. Its images and labels may not be redistributed, so only Mirror-CNR's own per-slice outputs are shared; the
  lesion labels, ground-truth areas, Dice values and evaluation-set membership are left out and can be recomputed
  with `scripts/prepare_ctich.py` and `scripts/evaluate_ctich.py` by anyone with access. The code is shared in line
  with the licence's requirement to share the code behind published results.

## Citation

If you use Mirror-CNR, please cite the paper:

```bibtex
@misc{bayattoksoz2026calibrated,
  author        = {Bayat Toks{\"o}z, Seda and I{\c{s}}{\i}k, G{\"u}ltekin},
  title         = {A calibrated mirror contrast-to-noise ratio localizes intracranial hemorrhage on non-contrast {CT}
                   without labels or fine-tuning},
  year          = {2026},
  eprint        = {2612.20688},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2612.20688}
}
```

The code and per-slice results can be cited through the Zenodo record (https://doi.org/10.5281/zenodo.25151912);
`CITATION.cff` lists both.

## Funding

This work was supported by the Scientific and Technological Research Council of Türkiye (TÜBİTAK) under the 3501
Career Development Program, grant number 125E601.

## License

MIT (code). The datasets keep their own licences.
