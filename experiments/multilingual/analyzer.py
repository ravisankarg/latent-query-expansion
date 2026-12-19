"""Language-specific text analysis for the unchanged Round 5 ranking rule."""
import ctypes
import ctypes.util
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import unicodedata

import numpy as np

ROUND = Path(__file__).resolve().parents[1] / 'round-05'
sys.path.insert(0, str(ROUND))
from focused import Focused

LANGUAGES = ('arabic', 'french', 'german', 'hindi', 'norwegian', 'spanish', 'tamil')


def tokens(text):
    """Retain letter marks such as dependent vowels in Hindi and Tamil."""
    out, buf = [], []
    for c in unicodedata.normalize('NFKC', text).casefold():
        if c.isalnum() or (buf and unicodedata.category(c).startswith('M')):
            buf.append(c)
        elif buf:
            out.append(''.join(buf))
            buf.clear()
    if buf:
        out.append(''.join(buf))
    return out


class Snowball:
    def __init__(self, language):
        if language not in LANGUAGES:
            raise ValueError('Unsupported language: ' + str(language))
        lib = ctypes.CDLL(ctypes.util.find_library('stemmer') or 'libstemmer.so.0d')
        ptr, string, integer = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
        lib.sb_stemmer_new.argtypes, lib.sb_stemmer_new.restype = [string, string], ptr
        lib.sb_stemmer_stem.argtypes, lib.sb_stemmer_stem.restype = [ptr, string, integer], ptr
        lib.sb_stemmer_length.argtypes, lib.sb_stemmer_length.restype = [ptr], integer
        lib.sb_stemmer_delete.argtypes, lib.sb_stemmer_delete.restype = [ptr], None
        self.lib = lib
        self.pointer = lib.sb_stemmer_new(language.encode('ascii'), b'UTF_8')
        if not self.pointer:
            raise RuntimeError(f'Install libstemmer with the {language} algorithm')

    def __call__(self, word):
        if len(word) < 3 or any(c.isdigit() for c in word):
            return word
        b = word.encode()
        p = self.lib.sb_stemmer_stem(self.pointer, b, len(b))
        if not p:
            raise MemoryError('Snowball failure')
        return ctypes.string_at(p, self.lib.sb_stemmer_length(self.pointer)).decode()

    def __del__(self):
        if getattr(self, 'pointer', None):
            self.lib.sb_stemmer_delete(self.pointer)


def lexical_index(texts, language, use_stemmer):
    # terms.py is hash-locked and binds its analyzer globally. Load an isolated
    # module for each index so neither the English arm nor other indexes change.
    spec = importlib.util.spec_from_file_location('local_terms', ROUND/'terms.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.words = tokens
    module.stem = lru_cache(maxsize=160000)(Snowball(language)) if use_stemmer else str
    return module.Evidence(texts)


class LocalizedFocused(Focused):
    """One instance per language-specific index, single thread per process."""
    def __init__(self, documents, texts, language, *, use_stemmer=True):
        X = np.asarray(documents, dtype=np.float32, order='C')
        if X.shape != (len(texts), 384) or len(X) < 32:
            raise ValueError('Expected at least 32 aligned 384-vectors')
        if not np.allclose(np.linalg.norm(X, axis=1), 1., atol=1.e-5):
            raise ValueError('Expected finite unit vectors')
        self.X = X
        self.evidence = lexical_index(texts, language, use_stemmer)
