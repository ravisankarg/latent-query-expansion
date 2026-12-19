"""Use the Focused policy on one query. No benchmark files or IDs required."""
from numbers import Integral

import numpy as np

from terms import Evidence
from vector import diff, project, scan, top, unit


class Focused:
    """Index the gallery texts once. Pass a frozen query vector and its text.

    The result is (unit vector, 15 ordered zero-based row numbers).
    Use omit only for an excluded self-match. Use one instance per worker.
    """

    def __init__(self, documents, texts):
        X = np.asarray(documents, dtype=np.float32, order='C')
        if X.ndim != 2 or X.shape != (len(texts), 384) or len(X) < 32:
            raise ValueError('Expected at least 32 documents with one 384-vector per text')
        if not np.allclose(np.linalg.norm(X, axis=1), 1., atol=1.e-5):
            raise ValueError('Document rows must be finite unit vectors')
        self.X = X
        self.evidence = Evidence(texts)

    def expand(self, query, text, omit=-1):
        X = self.X
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (384,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1., atol=1.e-5):
            raise ValueError('Expected a finite 384-dimensional unit query')
        if not isinstance(text, str) or not isinstance(omit, Integral) or not -1 <= omit < len(X):
            raise ValueError('Expected query text and an optional valid excluded row')
        q = unit(q)
        raw = scan(X, q, omit)
        z = diff(q, X[top(raw, 5)])
        s = scan(X, z, omit)
        b = top(s)
        bm, lex, information, clues, total = self.evidence.score(text, omit)

        # Gate on request specificity first, then on what each document explains.
        scale = np.log(len(X) - int(omit >= 0))
        if total < 2*scale or bm.max() <= 0:
            return z, b
        eligible = (clues >= 2) & (information >= max(.75*scale, .25*total))
        anchor = .7*s + .3*raw
        lo = np.median(anchor[np.isfinite(anchor)])
        semantic = (anchor - lo) / max(1.e-6, anchor.max() - lo)
        fused = .6*lex + .4*semantic
        # Retain the first five. Any other incumbent has a 0.05 head start.
        score = np.where(eligible, fused, -np.inf)
        score[b] = fused[b] + .05
        # Reproduce the benchmark's finite tie ordering inside the protected
        # prefix, which also fixes the order of the numerical constraints.
        score[b[:5]] = fused[b[:5]] + 100. + .05
        target = top(score)
        if set(target) == set(b):
            return z, b
        return project(X, z, s, target, omit) or (z, b)
