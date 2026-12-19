"""Exercise the language-specific index without downloading any model or corpus."""
import unittest

import numpy as np

from analyzer import LANGUAGES, LocalizedFocused, Snowball, lexical_index, tokens

EXAMPLES = {
    'arabic': ('المدارس', 'مدارس'),
    'french': ('maisons', 'maison'),
    'german': ('Häuser', 'haus'),
    'hindi': ('किताबों', 'किताब'),
    'norwegian': ('bøkene', 'bøk'),
    'spanish': ('jardines', 'jardin'),
    'tamil': ('மரங்கள்', 'மரங்'),
}


class Analyzers(unittest.TestCase):
    def test_language_and_index(self):
        self.assertEqual(set(EXAMPLES), set(LANGUAGES))
        for language, (word, base) in EXAMPLES.items():
            with self.subTest(language=language):
                self.assertEqual(tokens(word), [word.casefold()])
                stemmer = Snowball(language)
                self.assertEqual(stemmer(word.casefold()), base)
                self.assertEqual(stemmer('model123'), 'model123')
                docs = [word] + ['abc'] * 31
                index = lexical_index(docs, language, True)
                self.assertIn(base, index.word.vocab)
                self.assertEqual(index.score(word, -1)[3][0], 1)
                self.assertIn(word.casefold(), lexical_index(docs, language, False).word.vocab)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            lexical_index(['words'], 'unknown', True)

    def test_unicode(self):
        self.assertEqual(tokens('किताबों, மரங்கள். １２Ａ'), ['किताबों', 'மரங்கள்', '12a'])
        self.assertEqual(tokens('Häuser'), tokens('HA\u0308USER'))
        self.assertEqual(tokens('!  —'), [])

    def test_independent_instances(self):
        docs = ['maisons'] + ['texte'] * 31
        index = lexical_index(docs, 'french', True)
        control = lexical_index(docs, 'french', False)
        lexical_index(docs, 'tamil', True)
        self.assertEqual(index.score('maison', -1)[3][0], 1)
        self.assertEqual(control.score('maison', -1)[3][0], 0)
        self.assertEqual(index.score('maison', 0)[0][0], 0)

    def test_single_vector(self):
        rng = np.random.default_rng(2029)
        X = rng.standard_normal((64, 384), dtype=np.float32)
        X /= np.linalg.norm(X, axis=1)[:, None]
        search = LocalizedFocused(X, ['casa']*63 + ['jardines flores árboles'], 'spanish')
        v, ids = search.expand(X[0], 'jardín flor árbol', omit=0)
        score = X @ v
        score[0] = -np.inf
        np.testing.assert_array_equal(ids, np.argsort(-score, kind='stable')[:15])
        self.assertAlmostEqual(np.linalg.norm(v), 1, places=5)
        self.assertIn(63, ids)


if __name__ == '__main__':
    unittest.main()
