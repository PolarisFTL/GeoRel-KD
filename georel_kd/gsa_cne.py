"""Exact two-stage Geometry-Stratified Anchoring and Cross-Instance Negative Exchange."""
import numpy as np
import torch

from .gfa import normalize_rows


@torch.inference_mode()
def retrieve(g, e, labels, areas, sources, classes, device="cpu", block=256):
    """Use original box areas and distinct source IDs. Chunk query-by-candidate scores."""
    labels = np.asarray(labels)
    buckets = np.searchsorted([32**2, 96**2], np.asarray(areas), side="right")
    quota = {3: 2, 2: 4}[len(classes)]
    result = np.full((len(g), 4), -1, dtype=np.int64)
    global_vectors = torch.as_tensor(g, device=device)
    fused = torch.as_tensor(e, device=device)
    groups = torch.as_tensor(np.unique(sources, return_inverse=True)[1], device=device)
    # All four columns for a row are ordered by complementary class, then similarity.
    for level in range(3):
        rows = {c: torch.as_tensor(np.flatnonzero((labels == c) & (buckets == level)),
                                   device=device) for c in classes}
        for label, queries in rows.items():
            for pair, other in enumerate(c for c in classes if c != label):
                candidates = rows[other]
                k = min(50, len(candidates))
                if k < quota or not len(queries):
                    continue
                gallery = global_vectors[candidates].T
                gallery_groups = groups[candidates]
                for q in queries.split(block):
                    score = global_vectors[q] @ gallery
                    score.masked_fill_(groups[q, None] == gallery_groups[None, :], -torch.inf)
                    # A stable sort fixes ties at the shortlist boundary by train row.
                    order = score.argsort(dim=1, descending=True, stable=True)[:, :k]
                    similarities = score.gather(1, order)
                    shortlist = candidates[order]
                    rerank = torch.einsum("nd,nkd->nk", fused[q], fused[shortlist])
                    rerank.masked_fill_(~similarities.isfinite(), -torch.inf)
                    ids = rerank.argsort(dim=1, descending=True, stable=True)[:, :quota]
                    values = rerank.gather(1, ids)
                    chosen = shortlist.gather(1, ids).masked_fill(~values.isfinite(), -1)
                    result[q.cpu().numpy(), pair*quota:(pair+1)*quota] = chosen.cpu().numpy()
    result[(result < 0).any(axis=1)] = -1
    return result


def exchange(g, local, e, indices):
    """Return [self, negative 1..4] and a mask. Incomplete rows never borrow anchors."""
    valid = (indices >= 0).all(axis=1)
    refs = np.zeros((len(g), 5, 384), dtype=np.float32)
    refs[:, 0] = e
    for first in range(0, len(g), 2048):
        rows = first + np.flatnonzero(valid[first:first+2048])
        donors = indices[rows]
        switched = donors[:, [1, 0, 3, 2]]
        vectors, ok, _ = normalize_rows(
            (0.5*g[donors] + 0.5*local[switched]).reshape(-1, 384))
        if not ok.all():
            raise ValueError("Degenerate CNE midpoint")
        refs[rows, 1:] = vectors.reshape(len(rows), 4, 384)
    return refs, valid
