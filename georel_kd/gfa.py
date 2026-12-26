"""Pure NumPy geometry and pooling, independent of model or filesystem state."""
import numpy as np


def patch_content_weights(content_xyxy, image_hw=(224, 224), patch_hw=(16, 16)):
    """Fraction of each patch occupied by content; no segmentation implied.

    Coordinates must come from the actual pad/resize transform.
    Returns row-major H/P x W/P weights. Does not change image preprocessing.
    """
    h, w = image_hw
    ph, pw = patch_hw
    if min(h, w, ph, pw) <= 0 or h % ph or w % pw:
        raise ValueError('Image dimensions must be positive patch multiples')
    box = np.asarray(content_xyxy, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('Expected finite xyxy rectangle')
    x0, y0, x1, y1 = box
    if not (0 <= x0 <= x1 <= w and 0 <= y0 <= y1 <= h):
        raise ValueError('Content rectangle outside transformed image')
    xs = np.arange(w // pw) * pw
    ys = np.arange(h // ph) * ph
    dx = np.maximum(0, np.minimum(xs + pw, x1) - np.maximum(xs, x0))
    dy = np.maximum(0, np.minimum(ys + ph, y1) - np.maximum(ys, y0))
    return (dy[:, None] * dx[None, :] / (ph * pw)).astype(np.float32)


def normalize_rows(values, eps=1e-12):
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError('Expected N x D vectors')
    norms = np.linalg.norm(x, axis=1)
    valid = np.isfinite(x).all(axis=1) & np.isfinite(norms) & (norms > eps)
    out = np.zeros_like(x)
    out[valid] = x[valid] / norms[valid, None]
    return out, valid, norms


def pool_patch_tokens(tokens, weights):
    """Pool LayerNorm outputs first; then L2. Invalid rows are explicit zeros."""
    t = np.asarray(tokens, dtype=np.float32)
    m = np.asarray(weights, dtype=np.float32)
    if t.ndim != 3 or m.shape != t.shape[:2]:
        raise ValueError('Expected tokens N x P x D and weights N x P')
    if not np.isfinite(m).all() or np.any((m < 0) | (m > 1)):
        raise ValueError('Weights must be finite fractions in [0,1]')
    sums = m.sum(axis=1)
    finite = np.isfinite(t).all(axis=(1, 2))
    usable = finite & (sums > 0)
    pooled = np.zeros((len(t), t.shape[-1]), dtype=np.float32)
    pooled[usable] = np.einsum('np,npd->nd', m[usable], t[usable]) / sums[usable, None]
    out, valid, norms = normalize_rows(pooled)
    valid &= usable
    out[~valid] = 0
    return out, valid, {'pool_norm': norms, 'valid_fraction': sums / t.shape[1],
                        'nonzero_patch_count': (m > 0).sum(axis=1)}


def fuse_features(cls_vectors, local_vectors, beta=0.5):
    if not 0 <= beta <= 1:
        raise ValueError('beta outside [0,1]')
    g, gv, _ = normalize_rows(cls_vectors)
    l, lv, _ = normalize_rows(local_vectors)
    if g.shape != l.shape:
        raise ValueError('CLS/local shapes differ')
    mixed = (1-beta)*g + beta*l
    e, valid, norms = normalize_rows(mixed)
    valid &= (gv if beta == 0 else lv if beta == 1 else gv & lv)
    e[~valid] = 0
    return e, valid, {'mixed_norm': norms, 'cls_local_cosine': (g*l).sum(axis=1)}
