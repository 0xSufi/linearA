import json, random
exec(open("stage4_sardinia.py").read().split("jobs = [")[0])
res = {"greek_369": [], "sardinian_combined": [], "maori_369": []}
for s in range(6):
    r = random.Random(100 + s)
    g = significance(r.sample(lb, 700), r.sample(greek, 369), n_null=40, seed=s, nulls=("trigram",))
    res["greek_369"].append(g["trigram"]["z"])
    m = significance(la, r.sample([w for w in maori if len(w) >= 3], 369), n_null=40, seed=s, nulls=("trigram",))
    res["maori_369"].append(m["trigram"]["z"])
    p = significance(la, S["combined"], n_null=40, seed=10 + s, nulls=("trigram",))
    res["sardinian_combined"].append(p["trigram"]["z"])
    print(s, {k: round(v[-1], 2) for k, v in res.items()}, flush=True)
json.dump(res, open("stage4_power.json", "w"))
import numpy as np
for k, v in res.items():
    print(f"{k:20s} z per run {np.round(v, 2)}  mean {np.mean(v):+.2f}  runs with z>2: {sum(x > 2 for x in v)}/6")
