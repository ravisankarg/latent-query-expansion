"""Use empirical co-occurrence, including the dependence between query terms."""
import numpy as np

from policy import Expander as Base, requested, realize
from terms import words
from vector import top


def support(postings, text, candidates, omit):
    n = postings.n
    masks, weights = [], []
    for ix, _, w, _ in postings.matching(words(text)):
        if w < 1.5:
            continue
        mask = np.zeros(n, dtype=bool)
        mask[ix] = True
        if omit >= 0:
            mask[omit] = False
        if mask.any():
            masks.append(mask)
            weights.append(w)
    joint = np.full(n, n)
    if masks:
        masks = np.stack(masks)
        # Only the leaders of the two retrieval channels enter the comparison.
        # Count supporting rows against the complete eligible index.
        matches, inverse = np.unique(masks[:, candidates].T, axis=0, return_inverse=True)
        freq = np.array([np.all(masks[m], axis=0).sum() if m.sum() >= 2 else n for m in matches])
        joint[candidates] = freq[inverse.ravel()]
    else:
        masks = np.zeros((0, n), bool)
    return joint, masks, np.asarray(weights)


def plans(evidence, text, omit, raw, s, b):
    n = len(s) - int(omit >= 0)
    bm, lex, info, hits, _ = evidence.score(text, omit)
    if omit >= 0:
        bm[omit] = lex[omit] = -np.inf
    ldr = top(lex, min(n, 60))
    pool = np.union1d(b, ldr)
    freq, masks, weights = support(evidence.word, text, pool, omit)
    total = max(1.e-9, weights.sum())
    coverage = info / total
    rarity = np.maximum(0, np.log(n / freq) / np.log(n))
    semantic = .5*(raw + s)
    midpoint = np.median(semantic[np.isfinite(semantic)])
    dense = (semantic-midpoint) / max(1.e-6, semantic.max()-midpoint)
    mixture = .55*lex + .35*dense + .10*rarity
    priority = mixture.copy()
    priority[b[:5]] += 10.
    rare = (freq <= 15) & (hits >= 2) & (coverage >= .3)
    score = np.where(rare, mixture, -np.inf)
    score[b] = priority[b] + .05
    strong = ldr[rare[ldr]]
    if len(weights) < 3:
        strong = np.empty(0, int)
        score[:] = s
    # Is the best agreement concentrated on few documents?
    compact = len(weights) >= 3 and coverage.max() >= 1/3
    contenders = (info >= .5 * info.max()) & (hits >= 2)
    scarce = compact and 1 <= contenders.sum() <= 15
    select = ldr[contenders[ldr]][:10] if scarce else []
    missing = ~masks[:, b].any(axis=1)
    uncovered = weights[missing] @ masks[missing].astype(float)
    options = strong[uncovered[strong] >= np.log(n/15) * .5]
    covered = requested(b, options, priority, 3)
    # A mixture of two retrieval models under channel uncertainty.
    union = mixture.copy()
    union[b[:5]] += 10.
    union[ldr[:5]] += 10.
    distinct = compact and (hits.max() >= 3) and (np.sum(coverage >= .5) <= 15)
    return {'Joint support': top(score),
            'Joint list': requested(b, strong[:10], priority, 5),
            'Scarcity': requested(b, select, priority, 7),
            'Coverage floor': covered,
            'Two sources': top(union) if distinct else b}


class Expander(Base):
    def expand(self, query, text, omit=-1):
        pairs, raw, s = self.dense.query(query, omit)
        selections = plans(self.evidence, text, omit, raw, s, pairs['DIFF'][1])
        names, out = realize(self.dense.X, pairs, s, selections, omit)
        k = names.index('Joint support')
        if out['angle'][k] > 15.:
            k = names.index('DIFF')
        for key, array in out.items():
            out[key] = np.concatenate([array, array[k:k+1]])
        names.append('Joint bounded')
        return names, out
