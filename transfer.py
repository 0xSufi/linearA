"""Does pretraining on natural language (GPT-2, English web text) help model Linear A?
Each Linear A sign gets its own new embedding row; the transformer body is either pretrained or random init.
Same 5 folds and same syllabic next-sign metric as experiment.py."""
import os, sys, json, random, collections, numpy as np, torch, torch.nn.functional as F
os.environ.setdefault("HF_HOME", "/data4/ex-cc/linearA/hf")
from transformers import GPT2LMHeadModel, GPT2Config
from experiment import folds, eval_next, BOS, DEV, encode, batches
from prep import linear_a

PATH = "/data4/ex-cc/linearA/gpt2"


def build(stoi, pretrained):
    if pretrained:
        m = GPT2LMHeadModel.from_pretrained(PATH)
    else:
        m = GPT2LMHeadModel(GPT2Config.from_pretrained(PATH))
    m.resize_token_embeddings(len(stoi))  # sign ids are 0..V-1; reinitialize their rows
    with torch.no_grad():
        std = m.transformer.wte.weight.std()
        m.transformer.wte.weight.normal_(0, std.item())
    return m.to(DEV)


def train(tr_seqs, stoi, pretrained, seed, steps=3000):
    torch.manual_seed(seed); random.seed(seed)
    tr_seqs = list(tr_seqs); random.shuffle(tr_seqs)
    nv = len(tr_seqs) // 10
    tr, va = encode(tr_seqs[nv:], stoi), encode(tr_seqs[:nv], stoi)
    m = build(stoi, pretrained)
    emb = [p for n, p in m.named_parameters() if "wte" in n]
    body = [p for n, p in m.named_parameters() if "wte" not in n]
    opt = torch.optim.AdamW([{"params": emb, "lr": 1e-3}, {"params": body, "lr": 5e-5 if pretrained else 3e-4}], weight_decay=0.1)
    best, state, bad, step = 1e9, None, 0, 0
    while step < steps:
        for x, msk in batches(tr, 16, True):
            m.train()
            lg = m(x[:, :-1], attention_mask=msk[:, :-1].long()).logits
            l = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
            loss = (l * msk[:, 1:].reshape(-1)).sum() / msk[:, 1:].sum()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 100 == 0:
                v = val(m, va)
                if v < best - 1e-4:
                    best, state, bad = v, {k: t.detach().clone() for k, t in m.state_dict().items()}, 0
                else:
                    bad += 1
                if bad >= 6:
                    step = steps; break
    m.load_state_dict(state)
    return m.eval(), best


@torch.no_grad()
def val(m, enc):
    m.eval(); tot = n = 0
    for x, msk in batches(enc, 32, False):
        lg = m(x[:, :-1], attention_mask=msk[:, :-1].long()).logits
        l = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
        tot += (l * msk[:, 1:].reshape(-1)).sum().item(); n += msk[:, 1:].sum().item()
    return tot / n


def dists(m, stoi, vocab):
    idx = torch.tensor([stoi[w] for w in vocab], device=DEV)

    @torch.no_grad()
    def f(t):
        ids = [stoi[BOS]] + [stoi.get(w, 1) for w in t]
        out = []
        for i in range(0, len(t), 159):
            x = torch.tensor([ids[i:i + 160]], device=DEV)
            p = F.softmax(m(x).logits[0].float(), -1)[:, idx].cpu().numpy()
            out.extend(p[:min(159, len(t) - i)])
        return out
    return f


if __name__ == "__main__":
    la = linear_a()
    vocab = sorted({w for s in la for w in s["toks"]})
    stoi = {w: i for i, w in enumerate([BOS, "<unk>"] + vocab)}
    res = collections.defaultdict(list)
    for f, (tr, te) in enumerate(folds(la)):
        for pre in (True, False):
            m, _ = train(tr, stoi, pre, f)
            r = eval_next(dists(m, stoi, vocab), te, vocab, "la")
            res["gpt2-124M " + ("pretrained" if pre else "random-init")].append(r)
            print("fold", f, pre, r, file=sys.stderr, flush=True)
            del m; torch.cuda.empty_cache()
    out = {k: dict(bits=float(np.mean([r[0] for r in v])), bits_sd=float(np.std([r[0] for r in v])),
                   top1=float(np.mean([r[1] for r in v])), top5=float(np.mean([r[2] for r in v]))) for k, v in res.items()}
    json.dump(out, open("results_transfer.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
