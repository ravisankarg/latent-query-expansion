"""Corpus statistics for the text-permitted arm. No model, labels or query history."""
import ctypes
import ctypes.util
from collections import Counter
from functools import lru_cache
import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix

WORD = re.compile(r'[^\W_]+', re.UNICODE)


def words(text):
    return WORD.findall(unicodedata.normalize('NFKC', text).casefold())


class Stem:
    def __init__(self):
        lib = ctypes.CDLL(ctypes.util.find_library('stemmer') or 'libstemmer.so.0d')
        lib.sb_stemmer_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.sb_stemmer_new.restype = ctypes.c_void_p
        lib.sb_stemmer_stem.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        lib.sb_stemmer_stem.restype = ctypes.c_void_p
        lib.sb_stemmer_length.argtypes = [ctypes.c_void_p]
        lib.sb_stemmer_length.restype = ctypes.c_int
        lib.sb_stemmer_delete.argtypes = [ctypes.c_void_p]
        lib.sb_stemmer_delete.restype = None
        self.lib = lib
        self.ptr = lib.sb_stemmer_new(b'english', b'UTF_8')
        if not self.ptr:
            raise RuntimeError('Snowball English stemmer unavailable')

    @lru_cache(maxsize=160000)
    def __call__(self, word):
        if len(word) < 3 or not word.isalpha():
            return word
        raw = word.encode()
        ptr = self.lib.sb_stemmer_stem(self.ptr, raw, len(raw))
        if not ptr:
            raise MemoryError('Snowball error')
        return ctypes.string_at(ptr, self.lib.sb_stemmer_length(self.ptr)).decode()

    def __del__(self):
        if getattr(self, 'ptr', None):
            self.lib.sb_stemmer_delete(self.ptr)


stem = Stem()


@lru_cache(maxsize=160000)
def grams(t):
    s = '^' + t + '$'
    return tuple(s[i:i+4] for i in range(len(s)-3))


def features(tokens, kind):
    if kind == 'word':
        return Counter(map(stem, tokens))
    if kind == 'gram':
        return Counter(g for t in tokens for g in grams(t))
    if kind == 'pair':
        seq = [stem(t) for t in tokens]
        return Counter(zip(seq, seq[1:]))
    raise ValueError(kind)


class Postings:
    """Term-at-a-time index. BM25 and binary overlap use the same statistics."""
    def __init__(self, tokenized, kind):
        self.n, self.kind = len(tokenized), kind
        vocab = self.vocab = {}
        ptr, cols, freq = [0], [], []
        for tokens in tokenized:
            for key, count in features(tokens, kind).items():
                cols.append(vocab.setdefault(key, len(vocab)))
                freq.append(count)
            ptr.append(len(cols))
        mat = csr_matrix((np.array(freq, np.float32), np.asarray(cols, np.int32),
                          np.asarray(ptr, np.int32)), shape=(self.n, len(vocab)))
        lengths = mat.sum(axis=1).A1
        df = np.bincount(mat.indices, minlength=len(vocab))
        self.idf = np.log((self.n+1)/(df+.5))
        self.penalty = 1.2 * (.4 + .6 * lengths / max(1., lengths.mean()))
        self.post = mat.tocsc()

    def matching(self, tokens):
        for term, count in features(tokens, self.kind).items():
            k = self.vocab.get(term)
            if k is None:
                continue
            a, b = self.post.indptr[k:k+2]
            ix = self.post.indices[a:b]
            f = self.post.data[a:b]
            gain = 2.2 * f / (f + self.penalty[ix])
            yield ix, gain, self.idf[k], count

    def bm25(self, tokens):
        scores = np.zeros(self.n)
        for ix, gain, w, count in self.matching(tokens):
            scores[ix] += w * min(2., count**.5) * gain
        return scores


class Evidence:
    def __init__(self, docs):
        tokens = [words(d) for d in docs]
        self.word = Postings(tokens, 'word')
        self.gram = Postings(tokens, 'gram')
        self.pair = Postings(tokens, 'pair')
        self.n = len(tokens)

    def score(self, query, omit):
        tokens = words(query)
        bm, info, hits = np.zeros((3, self.n))
        total = 0.
        for ix, gain, w, count in self.word.matching(tokens):
            bm[ix] += w * min(2., count**.5) * gain
            # Ignore near-ubiquitous words. Count a clue only once per row.
            if w >= 1.5:
                info[ix] += w
                hits[ix] += 1
                total += w
        char = self.gram.bm25(tokens)
        pair = self.pair.bm25(tokens)
        for s in (bm, info, hits, char, pair):
            if omit >= 0:
                s[omit] = 0.
        # Different feature counts per word. Normalize by the best observed
        # match per channel, then limit the influence of correlated channels.
        def scale(scores):
            return scores / max(scores.max(), 1.e-12)
        lex = .50*scale(bm) + .20*scale(info) + .20*scale(char) + .10*scale(pair)
        return bm, lex, info, hits, total
