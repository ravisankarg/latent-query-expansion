"""Fast, deterministic tests without benchmark data or a model download."""
import unittest

import numpy as np

from competition import Expander as Competition
from focused import Focused
from policy import Expander
from terms import Evidence
from vector import Dense, project, scan, top


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(10)
        x = self.rng.normal(size=(250, 384)).astype('float32')
        self.X = x / np.linalg.norm(x, axis=1)[:, None]
        self.q = self.X[0].copy()

    def test_projection(self):
        X, z = self.X, self.q
        s = scan(X, z, 0)
        order = np.argsort(-s, kind='stable')
        for k in (1, 7, 15):
            # Do not select the row omitted from search.
            target = np.r_[order[:15-k], order[-k-1:-1]]
            v, ids = project(X, z, s, target, 0)
            self.assertAlmostEqual(np.linalg.norm(v), 1., places=5)
            self.assertEqual(set(ids), set(target))
            np.testing.assert_array_equal(ids, np.argsort(-scan(X, v, 0), kind='stable')[:15])
        with self.assertRaises(ValueError):
            project(X, z, s, np.arange(15), 0)

    def test_duplicate(self):
        self.X[15] = self.X[0]
        s = scan(self.X, self.q, -1)
        self.assertIsNone(project(self.X, self.q, s, np.arange(15)))

    def test_lexical(self):
        docs = ['zebra running', 'cats sleeping', 'zebra runs'] + ['unrelated']*33
        bm, lex, info, hits, total = Evidence(docs).score('zebra run', 2)
        self.assertEqual(hits[0], 2)
        self.assertEqual(info[0], total)
        self.assertEqual(bm[2], 0)
        self.assertEqual(lex.argmax(), 0)

    def test_ties(self):
        self.assertEqual(top(np.ones(20)).tolist(), list(range(15)))

    def test_empty(self):
        index = Expander(self.X, ['common words'] * len(self.X))
        names, out = index.expand(self.q, '', 0)
        for j, name in enumerate(names):
            if j >= 4:
                np.testing.assert_array_equal(out['ids'][1], out['ids'][j])
            self.assertNotIn(0, out['ids'][j])
            self.assertEqual(top(scan(self.X, out['vec'][j], 0)).tolist(), out['ids'][j].tolist())

    def test_label_free(self):
        docs = [f'alpha word {i} fruit tree' for i in range(len(self.X))]
        docs[18] += ' blue hydrangea flower'
        original = self.X.copy()
        names, out = Expander(self.X, docs).expand(self.q, 'blue hydrangea flower', 0)
        self.assertIn(18, out['ids'][names.index('Witness')])
        dense = Dense(self.X).query(self.q, 0)[0]
        for j, name in enumerate(names):
            if name in dense:
                np.testing.assert_array_equal(dense[name][0], out['vec'][j])
            self.assertEqual(top(scan(original, out['vec'][j], 0)).tolist(), out['ids'][j].tolist())
        np.testing.assert_array_equal(original, self.X)

    def test_standalone(self):
        docs = ['common words'] * len(self.X)
        _, base = Dense(self.X).query(self.q, 0)[0]['DIFF']
        chosen = next(i for i in range(1, len(self.X)) if i not in base)
        query = 'tulips roses daffodils orchids'
        docs[chosen] = query
        api = Focused(self.X, docs)
        vector, rows = api.expand(self.q, query, 0)
        self.assertIn(chosen, rows)
        self.assertTrue(set(base[:5]).issubset(rows))
        names, data = Expander(self.X, docs).expand(self.q, query, 0)
        j = names.index('Focused')
        np.testing.assert_array_equal(rows, data['ids'][j])
        np.testing.assert_array_equal(vector, data['vec'][j])
        # Repeating one clue cannot trigger the gate on its own.
        np.testing.assert_array_equal(api.expand(self.q, 'roses ' * 20, 0)[1], base)
        np.testing.assert_array_equal(api.expand(self.q, query, 0)[1], rows)

    def test_bad_input(self):
        docs = ['common words'] * len(self.X)
        with self.assertRaises(ValueError):
            Focused(self.X, docs[:-1])
        api = Focused(self.X, docs)
        for v in [np.zeros(384), np.ones(383), np.full(384, np.nan)]:
            with self.assertRaises(ValueError):
                api.expand(v, 'terms')
        with self.assertRaises(ValueError):
            api.expand(self.q, 'terms', len(self.X))

    def test_competitors(self):
        docs = ['common words'] * len(self.X)
        docs[9:11] = ['rose daffodil orchid'] * 2
        model = Competition(self.X, docs)
        for query in ('rose daffodil orchid', 'unseen', ''):
            names, out = model.expand(self.q, query, 0)
            for v, ids in zip(out['vec'], out['ids']):
                np.testing.assert_array_equal(top(scan(self.X, v, 0)), ids)
            self.assertLessEqual(out['angle'][names.index('Joint bounded')], 15.)


if __name__ == '__main__':
    unittest.main()
