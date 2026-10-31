"""Stage 1 - known-answer test. Linear B is deciphered (Greek). Can the matcher
 (a) retrieve the right Greek cognate for Linear B words, and
 (b) tell real Greek apart from fake Greek-like lexicons,
when the known lexicon is as small as the candidate lexicons available for Linear A?"""
import json, random, sys, numpy as np
from matcher import linear_b_unicode_to_phon, norm_greek, fit, significance

rows = [l.rstrip("\n").split("\t") for l in open("linear_b-greek.names.cog")][1:]
pairs = []
for lb, gr in rows:
    p = linear_b_unicode_to_phon(lb)
    if not p:
        continue
    g = [norm_greek(x) for x in gr.split("|")] if gr != "_" else []
    pairs.append((p, [x for x in g if len(x) >= 2]))
lost_all = sorted({p for p, _ in pairs})
gold = {p: set(g) for p, g in pairs}
greek_all = sorted({x for _, g in pairs for x in g})
print("Linear B words", len(lost_all), "with a Greek cognate", sum(1 for p in lost_all if gold[p]), "Greek lexicon", len(greek_all), file=sys.stderr)

out = {}
# (a) retrieval with the full lexicon
best, arg, _ = fit(lost_all, greek_all)
has = [i for i, p in enumerate(lost_all) if gold[p]]
acc = np.mean([greek_all[arg[i]] in gold[lost_all[i]] for i in has])
# identity-cost baseline (no learning)
best0, arg0, _ = fit(lost_all, greek_all, iters=0)
acc0 = np.mean([greek_all[arg0[i]] in gold[lost_all[i]] for i in has])
out["retrieval_top1_full"] = dict(learned=float(acc), no_learning=float(acc0), n=len(has))
print(out, file=sys.stderr, flush=True)

# (b) significance vs null lexicons at the sizes available for Linear A candidates;
#     lost side = a random 700 Linear B words (close to the ~700 usable Linear A words)
rng = random.Random(0)
for K in (80, 250, 400, 605):
    for rep in range(3):
        known = rng.sample(greek_all, min(K, len(greek_all)))
        lost = rng.sample(lost_all, 700)
        r = significance(lost, known, n_null=30, seed=rep)
        out[f"greek_K{K}_rep{rep}"] = r
        print(K, rep, "real %.3f" % r["real"], {k: {a: round(b, 3) for a, b in r[k].items()} for k in ("trigram", "shuffle")}, file=sys.stderr, flush=True)
json.dump(out, open("stage1_results.json", "w"), indent=1)
