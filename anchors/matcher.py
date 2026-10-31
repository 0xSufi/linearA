"""Sound-correspondence matcher + null-lexicon significance test.

lost words  : syllabic script words romanized to phoneme strings (Linear B / Linear A)
known words : candidate-language lexicon normalized to the same Latin alphabet
Model       : weighted edit distance whose substitution/insertion/deletion costs are learned by hard EM
              (align each lost word to its best known word, re-estimate costs from the most confident
              alignments). A simplified cousin of Luo, Cao & Barzilay (2019).
Test        : the same pipeline on fake lexicons sampled from a character-trigram model of the candidate
              (same size, same length distribution, same phonotactics). z = (null_mean - real) / null_sd.
              Positive z means the real lexicon fits better than chance matching explains.
"""
import random, math, unicodedata, collections
import numpy as np
from numba import njit

ALPHA = "aeioupbtdkgqmnlrszwjh"
VOW = set("aeiou")
IDX = {c: i for i, c in enumerate(ALPHA)}
A = len(ALPHA)


def enc(w):
    return np.array([IDX[c] for c in w if c in IDX], dtype=np.int64)


# ---------------- normalization ----------------
def strip_diacritics(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def norm_latin(w, y_is="i"):
    """Generic Latin transcription -> shared alphabet. Aspirates collapse, c->k, x->ks, v/f->w/p."""
    w = strip_diacritics(w.lower())
    w = w.replace("š", "s").replace("ḫ", "h")
    for a, b in (("ph", "p"), ("th", "t"), ("kh", "k"), ("ch", "k"), ("sh", "s"), ("qu", "q"), ("ts", "z"), ("tz", "z")):
        w = w.replace(a, b)
    out = []
    for c in w:
        c = {"c": "k", "x": "ks", "v": "w", "f": "p", "y": y_is, "ç": "s", "ñ": "n", "ŕ": "r", "ś": "s", "θ": "t", "χ": "k", "φ": "p"}.get(c, c)
        out.append(c)
    return "".join(ch for ch in "".join(out) if ch in IDX)


GREEK = dict(zip("αβγδεζηθικλμνξοπρσςτυφχψωfh", ["a", "b", "g", "d", "e", "z", "e", "t", "i", "k", "l", "m", "n", "ks", "o", "p", "r", "s", "s", "t", "u", "p", "k", "ps", "o", "w", "h"]))


def norm_greek(w):
    w = strip_diacritics(w.lower())
    return "".join(GREEK.get(c, "") for c in w)


def syllables_to_phon(sylls):
    """KU-RO -> kuro. Subscript variants: ra2 -> rja, others drop the index. Returns None for unread signs."""
    out = []
    for s in sylls:
        s = s.lower().replace("₂", "2").replace("₃", "3")
        if s.startswith("*") or not s:
            return None
        if s in ("ra2", "ro2"):
            s = "rj" + s[1]
        s = s.rstrip("23")
        s = s.replace("nw", "nw").replace("dw", "dw")
        if not all(c in IDX for c in s):
            return None
        out.append(s)
    return "".join(out)


def linear_b_unicode_to_phon(w):
    sylls = []
    for ch in w:
        name = unicodedata.name(ch, "")
        if "SYLLABLE" not in name:
            return None
        sylls.append(name.split()[-1])
    return syllables_to_phon(sylls)


# ---------------- weighted edit distance (numba) ----------------
@njit(cache=True)
def wed(x, y, S, D, I):
    n, m = len(x), len(y)
    M = np.empty((n + 1, m + 1))
    M[0, 0] = 0.0
    for i in range(1, n + 1):
        M[i, 0] = M[i - 1, 0] + D[x[i - 1]]
    for j in range(1, m + 1):
        M[0, j] = M[0, j - 1] + I[y[j - 1]]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a = M[i - 1, j - 1] + S[x[i - 1], y[j - 1]]
            b = M[i - 1, j] + D[x[i - 1]]
            c = M[i, j - 1] + I[y[j - 1]]
            M[i, j] = min(a, b, c)
    return M


@njit(cache=True)
def best_matches(Lcat, Loff, Kcat, Koff, S, D, I):
    nL, nK = len(Loff) - 1, len(Koff) - 1
    best = np.full(nL, 1e9); arg = np.zeros(nL, dtype=np.int64)
    for i in range(nL):
        x = Lcat[Loff[i]:Loff[i + 1]]
        for j in range(nK):
            y = Kcat[Koff[j]:Koff[j + 1]]
            c = wed(x, y, S, D, I)[len(x), len(y)] / len(x)
            if c < best[i]:
                best[i] = c; arg[i] = j
    return best, arg


@njit(cache=True)
def align_counts(x, y, S, D, I, cS, cD, cI):
    M = wed(x, y, S, D, I)
    i, j = len(x), len(y)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and abs(M[i, j] - (M[i - 1, j - 1] + S[x[i - 1], y[j - 1]])) < 1e-9:
            cS[x[i - 1], y[j - 1]] += 1; i -= 1; j -= 1
        elif i > 0 and abs(M[i, j] - (M[i - 1, j] + D[x[i - 1]])) < 1e-9:
            cD[x[i - 1]] += 1; i -= 1
        else:
            cI[y[j - 1]] += 1; j -= 1


def pack(words):
    arrs = [enc(w) for w in words]
    off = np.zeros(len(arrs) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(a) for a in arrs])
    return np.concatenate(arrs), off, arrs


def init_costs():
    S = np.ones((A, A))
    for a in ALPHA:
        for b in ALPHA:
            va, vb = a in VOW, b in VOW
            S[IDX[a], IDX[b]] = 0.0 if a == b else (0.6 if va and vb else 0.9 if not va and not vb else 1.4)
    D = np.array([0.5 if c in VOW else 0.9 for c in ALPHA])
    I = np.array([0.5 if c in VOW else 0.9 for c in ALPHA])
    return S, D, I


def fit(lost, known, iters=5, keep=0.5, prior=5.0):
    """Hard-EM over correspondences. Returns per-lost-word best cost, argmax index, final costs."""
    Lc, Lo, La = pack(lost); Kc, Ko, Ka = pack(known)
    S, D, I = init_costs()
    S0, D0, I0 = S.copy(), D.copy(), I.copy()
    for _ in range(iters):
        best, arg = best_matches(Lc, Lo, Kc, Ko, S, D, I)
        conf = np.argsort(best)[: max(1, int(len(best) * keep))]
        cS, cD, cI = np.zeros((A, A)), np.zeros(A), np.zeros(A)
        for i in conf:
            align_counts(La[i], Ka[arg[i]], S, D, I, cS, cD, cI)
        # p(b | a) incl. deletion; prior pseudo-counts follow the initial cost geometry
        pS = cS + prior * np.exp(-3 * S0)
        pD = cD + prior * np.exp(-3 * D0)
        Z = pS.sum(1) + pD
        S = -np.log(pS / Z[:, None]); D = -np.log(pD / Z)
        pI = cI + prior * np.exp(-3 * I0)
        I = -np.log(pI / (pI.sum() + cS.sum() + 1)) * 0.5
        # rescale so a perfect identity match costs ~0: subtract per-row minimum substitution cost
        S = S - S.min(1, keepdims=True)
    best, arg = best_matches(Lc, Lo, Kc, Ko, S, D, I)
    return best, arg, (S, D, I)


def score(best, frac=0.25):
    """Lexicon fit = mean cost of the best-matching `frac` of lost words (a real relative explains a subset
    of the vocabulary - loans/cognates - not all of it). Lower is better."""
    b = np.sort(best)
    return b[: max(1, int(len(b) * frac))].mean()


# ---------------- null lexicons ----------------
class CharLM:
    def __init__(self, words, n=3):
        self.n = n
        self.c = collections.defaultdict(collections.Counter)
        self.lens = [len(w) for w in words]
        for w in words:
            t = "^" * (n - 1) + w + "$"
            for i in range(n - 1, len(t)):
                self.c[t[i - n + 1:i]][t[i]] += 1

    def sample(self, rng, real, k):
        out, seen = [], set(real)
        tries = 0
        while len(out) < k and tries < k * 200:
            tries += 1
            L = rng.choice(self.lens)
            h, w = "^" * (self.n - 1), ""
            while len(w) < L + 3:
                c = self.c.get(h)
                if not c:
                    break
                ch = rng.choices(list(c), weights=list(c.values()))[0]
                if ch == "$":
                    break
                w += ch; h = (h + ch)[-(self.n - 1):]
            if len(w) >= 2 and abs(len(w) - L) <= 1 and w not in seen:
                out.append(w); seen.add(w)
        return out


def shuffled(rng, known):
    """Milder null: each real word with its letters permuted (same length and letter inventory)."""
    out = []
    for w in known:
        c = list(w); rng.shuffle(c); out.append("".join(c))
    return out


def significance(lost, known, n_null=20, seed=0, frac=0.25, nulls=("trigram", "shuffle")):
    rng = random.Random(seed)
    real_best, _, _ = fit(lost, known)
    real = score(real_best, frac)
    lm = CharLM(known)
    res = dict(real=float(real), n_known=len(known), n_lost=len(lost))
    for kind in nulls:
        gen = (lambda: lm.sample(rng, known, len(known))) if kind == "trigram" else (lambda: shuffled(rng, known))
        ns = [score(fit(lost, gen())[0], frac) for _ in range(n_null)]
        mu, sd = float(np.mean(ns)), float(np.std(ns) + 1e-9)
        res[kind] = dict(null_mean=mu, z=(mu - real) / sd, p=(1 + sum(n <= real for n in ns)) / (1 + n_null))
    return res
