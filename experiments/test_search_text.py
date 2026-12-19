"""Regression checks for raw-text search using synthetic frozen vectors."""
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

from search_text import LocalizedFocused, main, retrieve
import numpy as np


class SearchTextTest(unittest.TestCase):
    def setUp(self):
        # Place the sole lexical match outside the unexpanded top 15.
        self.X = np.zeros((64, 384), dtype=np.float32)
        self.X[:, 0] = .8 - .008 * np.arange(64)
        self.X[np.arange(64), np.arange(1, 65)] = np.sqrt(1 - self.X[:, 0]**2)
        self.q = np.eye(1, 384, dtype=np.float32)[0]
        self.docs = ['texte'] * 64
        self.docs[24] = 'maisons jardins fleurs'
        self.index = LocalizedFocused(self.X, self.docs, 'french')
        self.control = LocalizedFocused(self.X, self.docs, 'french', use_stemmer=False)

    def test_compare(self):
        text = 'maison jardin fleur'
        primary = retrieve(self.index, self.q, text)
        self.assertEqual(set(primary), {'rows', 'vector', 'cosine', 'diff_rows'})
        result = retrieve(self.index, self.q, text, control=self.control)
        self.assertEqual(primary, {k: result[k] for k in primary})
        self.assertEqual(result['without_stemming']['rows'], result['diff_rows'])
        self.assertEqual(result['added_by_stemming'], [24])
        self.assertEqual(result['removed_by_stemming'], [14])
        for group in (result, result['without_stemming']):
            scores = self.X @ np.asarray(group['vector'], np.float32)
            self.assertEqual(group['rows'], np.argsort(-scores, kind='stable')[:15].tolist())
            self.assertEqual(group['cosine'], scores[group['rows']].tolist())

    def test_same_set(self):
        out = retrieve(self.index, self.q, 'texte', control=self.control)
        self.assertEqual(out['rows'], out['without_stemming']['rows'])
        self.assertFalse(out['added_by_stemming'] or out['removed_by_stemming'])

    def test_reject_misaligned_index(self):
        other = LocalizedFocused(self.X[::-1], self.docs[::-1], 'french', use_stemmer=False)
        with self.assertRaisesRegex(ValueError, 'same document matrix'):
            retrieve(self.index, self.q, 'texte', control=other)

    def test_reject_english_comparison_before_loading(self):
        args = ['search_text.py', 'docs.json', '--encoder', 'model', '--language', 'english',
                '--compare-stemming']
        errors = StringIO()
        with patch('sys.argv', args), redirect_stderr(errors), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn('multilingual tokenizer', errors.getvalue())


if __name__ == '__main__':
    unittest.main()
