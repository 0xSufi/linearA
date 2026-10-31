"""What can be learned from the whole Linear A corpus? 5-fold CV by inscription.

Metrics are computed on held-out *syllabic* targets (Linear A) or letters (English control):
  bits/sign, top-1 / top-5 next-sign accuracy, and info gain = 1 - H_model / H_unigram
(the share of unigram uncertainty the model removes; comparable across scripts).
Masked restoration: hide one sign, rank candidates by full-sequence likelihood (uses both sides).
"""
import math, random, json, sys, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from prep import linear_a, english, SYL

DEV = "cuda"
BOS = "<s>"


def folds(seqs, k=5, seed=0):
    idx = list(range(len(seqs)))
    random.Random(seed).shuffle(idx)
    for f in range(k):
        te = set(idx[f::k])
        yield [seqs[i] for i in idx if i not in te], [seqs[i] for i in idx if i in te]


# ---------------- n-gram: interpolated absolute discounting ----------------
class NGram:
    def __init__(self, n, vocab, d=0.75):
        self.n, self.V, self.d = n, vocab, d

    def fit(self, seqs):
        self.c = [collections.defaultdict(collections.Counter) for _ in range(self.n)]
        for s in seqs:
            t = [BOS] * (self.n - 1) + s
            for i in range(self.n - 1, len(t)):
                for o in range(self.n):
                    self.c[o][tuple(t[i - o:i])][t[i]] += 1
        self.tot = [{h: sum(c.values()) for h, c in co.items()} for co in self.c]
        return self

    def prob(self, hist, w):
        p = 1.0 / len(self.V)
        for o in range(self.n):
            h = tuple(hist[len(hist) - o:]) if o else ()
            cnt = self.c[o].get(h)
            if not cnt:
                continue
            tot = self.tot[o][h]
            p = max(cnt[w] - self.d, 0) / tot + self.d * len(cnt) / tot * p
        return p

    def dist(self, hist):
        if not hasattr(self, "vi"):
            self.vi = {w: i for i, w in enumerate(self.V)}
        p = np.full(len(self.V), 1.0 / len(self.V))
        for o in range(self.n):
            h = tuple(hist[len(hist) - o:]) if o else ()
            cnt = self.c[o].get(h)
            if not cnt:
                continue
            tot = self.tot[o][h]
            c = np.zeros(len(self.V))
            for w, k in cnt.items():
                c[self.vi[w]] = k
            p = np.maximum(c - self.d, 0) / tot + self.d * len(cnt) / tot * p
        return p

    def seq_logp(self, s):
        t = [BOS] * (self.n - 1) + s
        return sum(math.log(self.prob(t[:i], t[i])) for i in range(self.n - 1, len(t)))


# ---------------- tiny GPT ----------------
class GPT(nn.Module):
    def __init__(self, V, d, L, heads=4, ctx=160, drop=0.3):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, L)
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        T = x.shape[1]
        h = self.drop(self.tok(x) + self.pos(torch.arange(T, device=x.device)))
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        return self.head(self.ln(self.tr(h, mask=mask, is_causal=True)))


def encode(seqs, stoi, ctx=160):
    out = []
    for s in seqs:
        ids = [stoi[BOS]] + [stoi.get(t, stoi["<unk>"]) for t in s["toks"]]
        for i in range(0, len(ids) - 1, ctx - 1):  # long English chunks
            out.append(ids[i:i + ctx])
    return out


def batches(enc, bs, shuffle):
    order = list(range(len(enc)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), bs):
        b = [enc[j] for j in order[i:i + bs]]
        T = max(len(x) for x in b)
        x = torch.zeros(len(b), T, dtype=torch.long)
        m = torch.zeros(len(b), T, dtype=torch.bool)
        for k, s in enumerate(b):
            x[k, :len(s)] = torch.tensor(s)
            m[k, :len(s)] = True
        yield x.to(DEV), m.to(DEV)


def train_gpt(train, stoi, d, L, steps=4000, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    random.shuffle(train := list(train))
    nv = max(1, len(train) // 10)
    tr, va = encode(train[nv:], stoi), encode(train[:nv], stoi)
    m = GPT(len(stoi), d, L).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.1)
    best, best_state, bad, step = 1e9, None, 0, 0
    while step < steps:
        for x, msk in batches(tr, 32, True):
            m.train()
            lg = m(x[:, :-1])
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
            loss = (loss * msk[:, 1:].reshape(-1)).sum() / msk[:, 1:].sum()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 100 == 0:
                v = eval_loss(m, va)
                if v < best - 1e-4:
                    best, best_state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
                else:
                    bad += 1
                if bad >= 8:
                    step = steps
                    break
    m.load_state_dict(best_state)
    return m.eval(), sum(p.numel() for p in m.parameters())


@torch.no_grad()
def eval_loss(m, enc):
    m.eval(); tot = n = 0
    for x, msk in batches(enc, 64, False):
        lg = m(x[:, :-1])
        l = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
        tot += (l * msk[:, 1:].reshape(-1)).sum().item(); n += msk[:, 1:].sum().item()
    return tot / n


# ---------------- evaluation ----------------
def is_target(tok, lang):
    return SYL.match(tok) is not None if lang == "la" else tok.isalpha()


def eval_next(dist_fn, test, vocab, lang):
    """dist_fn(tokens_before) -> prob vector over vocab. Returns bits, top1, top5 on targets."""
    vi = {w: i for i, w in enumerate(vocab)}
    bits, t1, t5, n = 0.0, 0, 0, 0
    for s in test:
        t = s["toks"]
        dists = dist_fn(t)
        for i, w in enumerate(t):
            if not is_target(w, lang) or w not in vi:
                continue
            p = dists[i]
            p = p / p.sum()
            bits -= math.log2(max(p[vi[w]], 1e-12))
            rank = (p > p[vi[w]]).sum()
            t1 += rank < 1; t5 += rank < 5; n += 1
    return bits / n, t1 / n, t5 / n, n


def ngram_dists(model):
    return lambda t: [model.dist(([BOS] * (model.n - 1) + t)[:i + model.n - 1]) for i in range(len(t))]


def gpt_dists(m, stoi, vocab):
    idx = torch.tensor([stoi[w] for w in vocab], device=DEV)

    @torch.no_grad()
    def f(t):
        ids = [stoi[BOS]] + [stoi.get(w, stoi["<unk>"]) for w in t]
        out = []
        for i in range(0, len(t), 159):
            x = torch.tensor([ids[i:i + 160]], device=DEV)
            p = F.softmax(m(x)[0], -1)[:, idx].cpu().numpy()
            out.extend(p[:min(159, len(t) - i)])
        return out
    return f


def unigram_entropy(train, test, vocab, lang):
    c = collections.Counter(w for s in train for w in s["toks"])
    tot = sum(c.values()) + len(vocab)
    return eval_next(lambda t: [np.array([(c[w] + 1) / tot for w in vocab])] * len(t), test, vocab, lang)


def run(seqs, lang, gpt_cfgs, k=5, restore=False, tag=""):
    vocab = sorted({w for s in seqs for w in s["toks"]})
    stoi = {w: i for i, w in enumerate([BOS, "<unk>"] + vocab)}
    res = collections.defaultdict(list)
    for f, (tr, te) in enumerate(folds(seqs, k)):
        trt = [s["toks"] for s in tr]
        res["unigram"].append(unigram_entropy(tr, te, vocab, lang))
        for n in (2, 3, 4):
            ng = NGram(n, vocab).fit(trt)
            res[f"{n}-gram"].append(eval_next(ngram_dists(ng), te, vocab, lang))
        for d, L in gpt_cfgs:
            m, npar = train_gpt(tr, stoi, d, L, seed=f)
            r = eval_next(gpt_dists(m, stoi, vocab), te, vocab, lang)
            res[f"gpt d{d} L{L} ({npar/1e3:.0f}k)"].append(r)
        if restore and f == 0:
            res["restore"] = restoration(te, trt, vocab, lang, m, stoi)
        print(tag, "fold", f, {k: tuple(round(x, 3) for x in v[-1]) for k, v in res.items() if k != "restore"}, file=sys.stderr, flush=True)
    out = {}
    H0 = np.mean([r[0] for r in res["unigram"]])
    for k_, v in res.items():
        if k_ == "restore":
            out[k_] = v; continue
        a = np.array([r[:3] for r in v])
        out[k_] = dict(bits=a[:, 0].mean(), bits_sd=a[:, 0].std(), top1=a[:, 1].mean(), top5=a[:, 2].mean(),
                       info_gain=1 - a[:, 0].mean() / H0, n_targets=int(sum(r[3] for r in v)))
    return out


def restoration(test, train_toks, vocab, lang, gpt, stoi, max_items=600):
    """Mask one target sign in a held-out inscription; rank all target-class candidates by full-sequence
    likelihood (so right context counts). Compare 3-gram vs GPT vs frequency baseline."""
    cands = [w for w in vocab if is_target(w, lang)]
    freq = collections.Counter(w for s in train_toks for w in s if w in cands)
    ng = NGram(3, vocab).fit(train_toks)
    items = [(s["toks"], i) for s in test for i, w in enumerate(s["toks"]) if is_target(w, lang)]
    random.Random(1).shuffle(items)
    items = items[:max_items]
    hits = collections.defaultdict(lambda: [0, 0, 0])
    fr_rank = {w: r for r, (w, _) in enumerate(freq.most_common())}
    for toks, i in items:
        gold = toks[i]
        # frequency baseline
        r = fr_rank.get(gold, len(cands))
        hits["frequency"][0] += r < 1; hits["frequency"][1] += r < 5; hits["frequency"][2] += r < 10
        # trigram: only local window matters
        lo, hi = max(0, i - 2), min(len(toks), i + 3)
        sc = []
        for c in cands:
            t = toks[:i] + [c] + toks[i + 1:]
            h = [BOS, BOS] + t
            sc.append(sum(math.log(ng.prob(h[:j + 2], t[j])) for j in range(lo, hi)))
        sc = np.array(sc); g = sc[cands.index(gold)]; r = (sc > g).sum()
        hits["3-gram"][0] += r < 1; hits["3-gram"][1] += r < 5; hits["3-gram"][2] += r < 10
        # gpt: full sequence log-likelihood for every candidate in one batch
        with torch.no_grad():
            base = [stoi[BOS]] + [stoi.get(w, 1) for w in toks][:159]
            if i + 1 >= len(base):
                continue
            x = torch.tensor(base, device=DEV).repeat(len(cands), 1)
            x[:, i + 1] = torch.tensor([stoi[c] for c in cands], device=DEV)
            lp = F.log_softmax(gpt(x[:, :-1]), -1).gather(-1, x[:, 1:, None])[..., 0].sum(-1).cpu().numpy()
        g = lp[cands.index(gold)]; r = (lp > g).sum()
        hits["gpt"][0] += r < 1; hits["gpt"][1] += r < 5; hits["gpt"][2] += r < 10
    n = len(items)
    return {k: dict(top1=v[0] / n, top5=v[1] / n, top10=v[2] / n) for k, v in hits.items()} | {"n": n, "n_candidates": len(cands)}


if __name__ == "__main__":
    cfgs = [(32, 1), (64, 2), (128, 4)]
    la = linear_a()
    N = sum(len(s["toks"]) for s in la)
    results = {"linear_a": run(la, "la", cfgs, restore=True, tag="LA")}
    for frac in (0.25, 0.5):
        sub = random.Random(0).sample(la, int(len(la) * frac))
        results[f"linear_a_{int(frac*100)}pct"] = run(sub, "la", [(64, 2)], tag=f"LA{frac}")
    for mult in (1, 10, 50):
        en = english(N * mult)
        results[f"english_x{mult}"] = run(en, "en", cfgs if mult > 1 else cfgs, restore=(mult == 1), tag=f"EN{mult}")
    json.dump(results, open("results.json", "w"), indent=1, default=float)
    print(json.dumps(results, indent=1, default=float))
