import json, random, numpy as np
exec(open("stage4_sardinia.py").read().split("jobs = [")[0])
K = S["combined_v2"]; n = len(K)
res = {"greek_same_size": [], "maori_same_size": [], "sardinian_v2": []}
for s in range(6):
    r = random.Random(200 + s)
    res["greek_same_size"].append(significance(r.sample(lb, 700), r.sample(greek, n), n_null=40, seed=s, nulls=("trigram",))["trigram"]["z"])
    res["maori_same_size"].append(significance(la, r.sample([w for w in maori if len(w) >= 3], n), n_null=40, seed=s, nulls=("trigram",))["trigram"]["z"])
    # vary the Sardinian lexicon too (90% bootstrap subsample) so its spread is comparable to the controls
    res["sardinian_v2"].append(significance(la, r.sample(K, int(n * 0.9)), n_null=40, seed=s, nulls=("trigram",))["trigram"]["z"])
    print(s, {k: round(v[-1], 2) for k, v in res.items()}, flush=True)
json.dump(res, open("stage4b_results.json", "w"))
print("lexicon size", n)
for k, v in res.items():
    print(f"{k:18s} z {np.round(v, 2)}  mean {np.mean(v):+.2f}  z>2: {sum(x > 2 for x in v)}/6")
