"""Mirror-CNR: label-free, training-free lesion localization on non-contrast head CT.

This module is a faithful, dependency-light extraction of the code used for the preregistered experiments in the
paper. Every constant below is the frozen value used there; nothing is tuned with labels.

Pipeline for one axial slice (HU values):
  1. brain mask and midline (symmetry of the brain mask);
  2. mirror-difference map d = S - R(S) of the normalized-smoothed parenchyma, for sigma in {2, 4} pixels;
  3. for each threshold e in {2, 4, 6, 10, 15} HU, the largest connected component of {s * d >= e} (>= 30 pixels)
     gives a candidate box (s = +1 hemorrhage, -1 ischemia);
  4. each box prompts a frozen promptable segmenter (MedSAM2 in the paper);
  5. each candidate mask gets a size-calibrated contrast-to-noise ratio (CNR) from its ring and mirror contrasts and
     a noise-area law tau(n) = a * n**beta fitted once without labels;
  6. the candidate with the highest CNR is the output; the slice score is that CNR (Rose criterion: >= 3 or >= 5).
"""
import math

import numpy as np
from scipy import ndimage

# ---------------------------------------------------------------------------------------------------- constants
BONE_HU, BRAIN_LO_HU, BRAIN_HI_HU = 300.0, -20.0, 100.0
CALCIFICATION_HU = 100.0           # upper bound for lesion pixels (excludes calcification)
PARENCHYMA_HU = (15.0, 100.0)
RING_MM = (3.0, 5.0)
SIGN = {'hemorrhage': 1.0, 'ischemia': -1.0}
SIGMAS = (2.0, 4.0)
THRESHOLDS = (2.0, 4.0, 6.0, 10.0, 15.0)
MIN_COMPONENT = 30                 # pixels
MIN_N = 30                         # pixels inside the brain needed for a CNR
MIN_BRAIN = 2000                   # slices with a smaller brain mask are not processed
ROSE = (3.0, 5.0)


# ---------------------------------------------------------------------------------------------- binary morphology
def _shift(m, dy, dx):
    o = np.zeros_like(m)
    h, w = m.shape
    o[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = m[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
    return o


def dilate(m, n):
    """n dilation steps alternating a plus and a square kernel (approximate disk)."""
    m = m.copy()
    for i in range(n):
        nb = [(0, 1), (0, -1), (1, 0), (-1, 0)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if i % 2 else [])
        y = m.copy()
        for dy, dx in nb:
            y |= _shift(m, dy, dx)
        m = y
    return m


def _convex_hull(points):
    """Andrew's monotone chain; points (x, y)."""
    p = sorted(set(map(tuple, points)))
    if len(p) < 3:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return lower[:-1] + upper[:-1]


def _inside_hull(hull, shape):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.ones(shape, bool)
    for (x0, y0), (x1, y1) in zip(hull, hull[1:] + hull[:1]):
        inside &= (x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0) >= 0
    return inside


# ------------------------------------------------------------------------------------------- brain mask, midline
def brain_mask(hu):
    """Head = largest connected region with HU > -300. Skull = largest bone component (HU > 300) of the head plus
    bone fragments whose centroid lies inside its convex hull. Brain = convex hull of the skull minus dilated bone,
    restricted to -20 <= HU <= 100."""
    soft = hu > -300
    lab, n = ndimage.label(soft)
    if n == 0:
        return np.zeros(hu.shape, bool)
    head = lab == (1 + int(np.argmax(ndimage.sum(soft, lab, range(1, n + 1)))))
    bone = (hu > BONE_HU) & head
    blab, bn = ndimage.label(bone)
    if bn == 0:
        return np.zeros(hu.shape, bool)
    size = ndimage.sum(bone, blab, range(1, bn + 1))
    main = 1 + int(np.argmax(size))
    ys, xs = np.nonzero(blab == main)
    if len(xs) < 50:
        return np.zeros(hu.shape, bool)
    step = max(1, len(xs) // 20000)
    hull0 = _inside_hull(_convex_hull(np.stack([xs[::step], ys[::step]], 1)), hu.shape)
    centres = ndimage.center_of_mass(bone, blab, range(1, bn + 1))
    keep = [i + 1 for i, (cy, cx) in enumerate(centres) if hull0[int(round(cy)), int(round(cx))]]
    bone = np.isin(blab, keep + [main])
    ys, xs = np.nonzero(bone)
    step = max(1, len(xs) // 20000)
    hull = _convex_hull(np.stack([xs[::step], ys[::step]], 1))
    inside = _inside_hull(hull, hu.shape) & ~ndimage.binary_dilation(bone)
    return inside & (hu >= BRAIN_LO_HU) & (hu <= BRAIN_HI_HU)


def _reflect(px, py, line):
    """Reflect points about line = (x0, y0, angle in degrees, clockwise from vertical)."""
    x0, y0, ang = line
    ux, uy = math.sin(math.radians(ang)), math.cos(math.radians(ang))
    dx, dy = px - x0, py - y0
    t = dx * ux + dy * uy
    return 2 * (x0 + t * ux) - px, 2 * (y0 + t * uy) - py


def midline(brain, search=40, angle_search=30):
    """Line that maximizes the overlap of the brain mask with its reflection: coarse search on a 4x downsampled
    grid (2 px, 2 degrees), then fine search on a 2x grid (0.5 px, 0.5 degrees). Returns (x0, y0, angle)."""
    h, w = brain.shape
    if not brain.any():
        return (w / 2, h / 2, 0.0)
    ys, xs = np.nonzero(brain)
    cx, cy = float(xs.mean()), float(ys.mean())

    def scorer(k):
        kb = brain[::k, ::k]
        ky, kx = np.nonzero(kb)
        hk, wk = kb.shape

        def score(c):
            rx, ry = _reflect(kx * k, ky * k, c)
            rx, ry = np.round(rx / k).astype(int), np.round(ry / k).astype(int)
            ok = (rx >= 0) & (rx < wk) & (ry >= 0) & (ry < hk)
            ok[ok] = kb[ry[ok], rx[ok]]
            if ok.sum() < 50:
                return -1.0
            return float(ok.sum())
        return score
    s4 = scorer(4)
    best = max(((s4((x0, cy, a)), (x0, cy, a)) for x0 in np.arange(cx - search, cx + search + 1, 2)
                for a in np.arange(-angle_search, angle_search + 1, 2)), key=lambda z: z[0])[1]
    s2 = scorer(2)
    best = max(((s2((x0, cy, a)), (x0, cy, a)) for x0 in np.arange(best[0] - 2, best[0] + 2.01, 0.5)
                for a in np.arange(best[2] - 2, best[2] + 2.01, 0.5)), key=lambda z: z[0])[1]
    return tuple(float(v) for v in best)


def reflect_image(m, line):
    """Nearest-neighbour reflection of an array about the midline."""
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rx, ry = _reflect(xx, yy, line)
    rx, ry = np.round(rx).astype(int), np.round(ry).astype(int)
    ok = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
    o = np.zeros_like(m)
    o[ok] = m[ry[ok], rx[ok]]
    return o


# --------------------------------------------------------------------------------------------------- candidates
def mirror_difference(hu, brain, line, sigma):
    """d = S - R(S), S = normalized Gaussian smoothing of HU over the parenchyma (defined where the smoothed weight
    exceeds 0.3); zero outside the brain or where undefined."""
    w = (brain & (hu >= PARENCHYMA_HU[0]) & (hu <= PARENCHYMA_HU[1])).astype(np.float32)
    num = ndimage.gaussian_filter(np.where(w > 0, hu, 0).astype(np.float32), sigma)
    den = ndimage.gaussian_filter(w, sigma)
    s = np.where(den > 0.3, num / np.maximum(den, 1e-6), np.nan)
    sr = reflect_image(np.nan_to_num(s, nan=-9999.0), line)
    sr = np.where(sr < -9000, np.nan, sr)
    d = s - sr
    return np.where(np.isfinite(d) & brain, d, 0.0)


def largest_components(m, k=3):
    """Up to k largest 4-connected components with at least MIN_COMPONENT pixels, largest first. The method uses the
    first (largest) one; k = 3 reproduces the batch of prompts used in the paper (the extra masks are not used)."""
    lab, n = ndimage.label(m)
    if n == 0:
        return []
    size = ndimage.sum(m, lab, range(1, n + 1))
    order = np.argsort(-size)
    return [lab == (i + 1) for i in order[:k] if size[i] >= MIN_COMPONENT]


def bbox(m):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


# ---------------------------------------------------------------------------------------------------- evidence
def _median(hu, m):
    return float(np.median(hu[m])) if m.any() else float('nan')


def contrasts(hu, mask, brain, line, px_mm):
    """Raw (unsigned) ring and mirror contrasts of a candidate mask and its size n.
    core = mask & brain & HU <= 100; ring = 3-5 mm band around the mask inside the parenchyma;
    mirror = reflection of the mask inside the brain, HU <= 100."""
    if not mask.any():
        return 0, float('nan'), float('nan')
    core = mask & brain & (hu <= CALCIFICATION_HU)
    r3, r5 = (max(1, round(r / px_mm)) for r in RING_MM)
    ring = (dilate(mask, r5) & ~dilate(mask, r3) & brain & (hu >= PARENCHYMA_HU[0]) & (hu <= PARENCHYMA_HU[1]))
    c1 = _median(hu, core) - _median(hu, ring)
    mir = reflect_image(mask, line) & brain & (hu <= CALCIFICATION_HU)
    c2 = _median(hu, core) - _median(hu, mir)
    return int(core.sum()), c1, c2


def tau(law, key, n):
    return math.exp(law[key]['log_a']) * n ** law[key]['beta']


def cnr(n, c1, c2, sign, law):
    """Size-calibrated CNR = min(s*c1/tau_ring(n), s*c2/tau_mirror(n)); -inf if undefined."""
    if n < MIN_N or not (np.isfinite(c1) and np.isfinite(c2)):
        return -math.inf
    return min(sign * c1 / tau(law, 'C1_ham', n), sign * c2 / tau(law, 'C2_ham', n))


def fit_noise_law(n, c1, c2, bins=12):
    """Noise-area law from raw contrasts of many candidates (no labels): in `bins` equal-count bins of log n, the
    robust spread (MAD x 1.4826) of each raw contrast; least squares of log tau on log n."""
    out = {}
    n = np.asarray(n, float)
    for key, v in (('C1_ham', np.asarray(c1, float)), ('C2_ham', np.asarray(c2, float))):
        ok = (n >= MIN_N) & np.isfinite(v)
        nn, vv = n[ok], v[ok]
        ln = np.log(nn)
        edges = np.quantile(ln, np.linspace(0, 1, bins + 1))
        xs, ys = [], []
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            m = (ln >= a) & ((ln < b) if i < bins - 1 else (ln <= b))
            x = vv[m]
            xs.append(float(ln[m].mean()))
            ys.append(float(math.log(np.median(np.abs(x - np.median(x))) * 1.4826)))
        beta, a0 = np.polyfit(xs, ys, 1)
        out[key] = dict(log_a=float(a0), beta=float(beta), bins=dict(log_n=xs, log_tau=ys), n_candidates=int(len(vv)))
    return out


# ------------------------------------------------------------------------------------------------------- method
def mirror_cnr(hu, px_mm, lesion_type, segment, law):
    """Run Mirror-CNR on one slice.

    hu: 2D float array in HU; px_mm: pixel spacing (mm); lesion_type: 'hemorrhage' or 'ischemia';
    segment(boxes) -> list of boolean masks, one per box [x0, y0, x1, y1] (the segmenter must already hold this
    slice's image, see MedSAM2Segmenter.set_slice); law: noise-area law (dict with 'C1_ham' and 'C2_ham').

    Returns dict(status, score, mask, box, sigma, threshold, candidates, line, brain_pixels).
    """
    sign = SIGN[lesion_type]
    brain = brain_mask(hu)
    if brain.sum() < MIN_BRAIN:
        return dict(status='brain mask too small', score=-math.inf, mask=np.zeros(hu.shape, bool), box=None,
                    sigma=None, threshold=None, candidates=[], line=None, brain_pixels=int(brain.sum()))
    line = midline(brain)
    cands, best, best_mask = [], None, np.zeros(hu.shape, bool)
    for sg in SIGMAS:
        d = mirror_difference(hu, brain, line, sg)
        for e in THRESHOLDS:
            comps = largest_components(brain & (sign * d >= e), 3)
            if not comps:
                continue
            masks = segment([bbox(c) for c in comps])
            m = masks[0]                      # Mirror-CNR uses the largest component only
            n, c1, c2 = contrasts(hu, m, brain, line, px_mm)
            k = cnr(n, c1, c2, sign, law)
            c = dict(sigma=sg, threshold=e, box=bbox(comps[0]), n=n, ring_contrast=c1, mirror_contrast=c2,
                     cnr=k if np.isfinite(k) else -1e9)
            cands.append(c)
            if best is None or c['cnr'] > best['cnr']:
                best, best_mask = c, m
    if best is None:
        return dict(status='no candidate', score=-math.inf, mask=best_mask, box=None, sigma=None, threshold=None,
                    candidates=cands, line=line, brain_pixels=int(brain.sum()))
    return dict(status='ok', score=best['cnr'], mask=best_mask, box=best['box'], sigma=best['sigma'],
                threshold=best['threshold'], candidates=cands, line=line, brain_pixels=int(brain.sum()))


def dice(a, b):
    s = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / s if s else float('nan')
