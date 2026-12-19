"""Round 5. Corpus-independent single query policies under expanded input rules."""
import numpy as np

from terms import Evidence
from vector import Dense, angle, project, top


def rr(score):
    order = np.argsort(-score, kind='stable')
    return 1. / (31 + np.argsort(order))


def requested(b, incoming, priority, limit):
    """Merge a prefix from one system with the strongest remaining incumbents."""
    ids = [i for i in incoming if i not in b][:limit]
    if not ids:
        return b
    keep = b[np.argsort(-priority[b], kind='stable')[:15-len(ids)]]
    return np.r_[keep, ids]


def targets(b, s, raw, signals, omit):
    bm, lex, info, hits, total = signals
    N = len(s) - int(omit >= 0)
    scale = np.log(N)
    # Keep the first five feedback positions in protected policies.
    anchor = .7*s + .3*raw
    usable = np.isfinite(anchor)
    if omit >= 0:
        lex[omit] = bm[omit] = -np.inf
    if bm.max() <= 0:
        return {key: b for key in TEXT}
    # Only nonzero text evidence can occupy a purely lexical slot.
    sparse = np.where(bm > 0, bm, anchor - 2)
    hybrid = rr(s) + np.where(bm > 0, rr(bm), 0)
    lo, hi = np.median(anchor[usable]), anchor.max()
    sem = (anchor - lo) / max(hi - lo, 1.e-6)
    fused = .6*lex + .4*sem
    priority = fused.copy()
    priority[b[:5]] += 100.
    strong = (hits >= 2) & (info >= .75*scale) & (info >= .25*total)
    # If the summed information in a query is below the cost of specifying
    # two rows, avoid inferring a single narrow intent from a broad request.
    enough = total >= 2 * scale
    specific = strong & enough
    eligible = top(np.where(specific, lex, -np.inf), 10)
    eligible = eligible[specific[eligible]]
    candidates = top(lex, 10)
    open_guard = candidates[strong[candidates]]
    # A short description with enough distinctive clues may require both
    # lexical and semantic retrieval. Split 15 slots between the two lists.
    concise = enough and total <= 8 * scale
    safe = np.where(specific, fused, -np.inf)
    safe[b] = priority[b] + .05
    return {
        'BM25': top(sparse),
        'Rank fusion': top(hybrid),
        'Evidence open': top(fused),
        'Two clues': requested(b, open_guard, priority, 5),
        'Focused': top(safe),
        'Witness': requested(b, eligible, priority, 5),
        'Split budget': requested(b, candidates, priority, 7) if concise else b,
    }


TEXT = ('BM25', 'Rank fusion', 'Evidence open', 'Two clues', 'Focused', 'Witness', 'Split budget')


class Expander:
    """Construct once with normalized document rows and corresponding texts."""
    def __init__(self, X, docs):
        if X.shape != (len(docs), 384) or len(X) < 32 or X.dtype != np.float32:
            raise ValueError('Expected at least 32 float32 rows of dimension 384')
        if not np.allclose(np.linalg.norm(X, axis=1), 1., atol=1.e-5):
            raise ValueError('Expected unit rows')
        self.dense = Dense(X)
        self.evidence = Evidence(docs)

    def expand(self, query, text, omit=-1):
        X = self.dense.X
        if not -1 <= omit < len(X) or query.shape != (384,) or not np.isfinite(query).all() or not query.any():
            raise ValueError('Invalid query or exclusion')
        pairs, raw, s = self.dense.query(query, omit)
        z, b = pairs['DIFF']
        signals = self.evidence.score(text, omit)
        selections = targets(b, s, raw, signals, omit)
        return realize(X, pairs, s, selections, omit)


def realize(X, pairs, s, selections, omit):
    z, b = pairs['DIFF']
    cache = {tuple(sorted(b)): (z, b)}
    failures = set()
    for name, target in selections.items():
        key = tuple(sorted(target))
        if key not in cache:
            cache[key] = project(X, z, s, target, omit)
        result = cache[key]
        if result is None:
            failures.add(name)
            result = (z, b)
        pairs[name] = result
    names = list(pairs)
    return names, dict(ids=np.stack([pairs[k][1] for k in names]).astype('int32'),
                       vec=np.stack([pairs[k][0] for k in names]),
                       angle=np.array([angle(z, pairs[k][0]) for k in names]),
                       failed=np.array([k in failures for k in names]))
