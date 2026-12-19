"""Run Focused and independently check its exact top 15 on a synthetic gallery.

No model or dataset download. Each row has one component along the query
and a private orthogonal component. This makes the original order explicit.
The query vector is deliberately held fixed across three text inputs.
"""
import argparse
import json

import numpy as np

from focused import Focused
from vector import angle, diff, unit


def example():
    n = 64
    texts = [f'Garden guide {i+1} for the spring season' for i in range(n)]
    texts[24] = 'Garden guide for orchids in a greenhouse during frost'
    texts[31] = 'Garden guide for orchids and ferns'
    texts[44] = 'Garden guide for greenhouse lighting'
    texts[51] = 'Garden guide for frost damage'

    query = np.eye(1, 384, dtype=np.float32)[0]
    X = np.zeros((n, 384), np.float32)
    X[:, 0] = .8 - .008 * np.arange(n)
    X[np.arange(n), np.arange(1, n+1)] = np.sqrt(1 - X[:, 0]**2)
    search = Focused(X, texts)

    def order(v):
        return np.argsort(-(X @ v), kind='stable')

    initial = order(query)
    z = diff(unit(query), X[initial[:5]])
    base = order(z)
    runs = []
    for text in ['orchids greenhouse frost', 'orchids greenhouse', 'orchids orchids orchids']:
        v, result = search.expand(query, text)
        scores = X @ v
        # Always verify the complete ordered list from the actual returned vector.
        assert np.isclose(np.linalg.norm(v), 1., atol=1e-5)
        assert np.array_equal(order(v)[:15], result)
        assert set(base[:5]).issubset(result)
        _, _, info, hits, total = search.evidence.score(text, -1)
        runs.append(dict(query=text, clues=int(hits[24]), total=round(total, 3),
                         matched=round(info[24], 3), threshold=round(2*np.log(n), 3),
                         required=round(max(.75*np.log(n), .25*total), 3),
                         before=int(np.where(base == 24)[0][0])+1,
                         after=int(np.where(order(v) == 24)[0][0])+1,
                         angle=round(angle(z, v), 3),
                         gap=round(float(scores[result[-1]] - scores[order(v)[15]]), 7),
                         rows=(result+1).tolist()))
    assert runs[0]['before'] > 15 >= runs[0]['after']
    assert all(r['rows'] == (base[:15]+1).tolist() for r in runs[1:])
    return dict(count=n, document=texts[24], number=25, base=(base[:15]+1).tolist(), runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    demo = example()
    if args.json:
        print(json.dumps(demo, indent=2))
    else:
        print('Synthetic gallery, one-based document numbers')
        print('Guide 25:', demo['document'])
        print('DIFF top 15:', demo['base'])
        for run in demo['runs']:
            print('\nQuery:', run['query'])
            print('Distinct clues:', run['clues'], 'Information:', run['total'],
                  'Required:', run['threshold'])
            print('Guide 25 rank:', run['before'], '->', run['after'])
            print('Focused top 15:', run['rows'])
            print('Verified by exact scan. Rank 15 minus rank 16:', run['gap'])
