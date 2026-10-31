"""Stage 4 - Paleo-Sardinian with a larger lexicon (Pittau toponyms + substrate appellatives), incl. the
Ugas/Ilienses regional contrast (south+Barbagia vs north). Trigram null only (the shuffle null is invalid
for CV languages, see stage 3). Linear B -> Greek at the same lexicon size is the positive control."""
import json, random, sys
from matcher import significance, syllables_to_phon, linear_b_unicode_to_phon, norm_greek

rng = random.Random(0)
d = json.load(open("../data/inscriptions.json"))
la = sorted({p for v in d.values() for w in v.get("transliteratedWords", []) if len(w.split("-")) >= 2
             and (p := syllables_to_phon(w.split("-"))) and len(p) >= 3})
lb = sorted({p for l in open("linear_b-greek.names.cog").readlines()[1:] if (p := linear_b_unicode_to_phon(l.split("\t")[0]))})
greek = sorted({norm_greek(x) for l in open("linear_b-greek.cog").readlines()[1:] for x in l.rstrip("\n").split("\t")[1].split("|") if len(x) > 2})
maori = [w for w in json.load(open("lex_maori.json"))]
from matcher import norm_latin
maori = sorted({norm_latin(w) for w in maori if w and not any(c in w for c in " /`-*")} - {""})
S = json.load(open("sardinian/paleosardinian_final.json"))

jobs = [
    ("CONTROL+ Linear B vs Greek (same size as Sardinian combined)", rng.sample(lb, 700), rng.sample(greek, len(S["combined"]))),
    ("CONTROL- Linear A vs Maori (same size)", la, rng.sample([w for w in maori if len(w) >= 3], len(S["combined"]))),
    ("Linear A vs Paleo-Sardinian combined", la, S["combined"]),
    ("Linear A vs Paleo-Sardinian substrate appellatives", la, S["substrate_appellatives"]),
    ("Linear A vs south Sardinian toponyms (Ilienses area)", la, S["south_toponyms"]),
    ("Linear A vs north Sardinian toponyms (Corsi/Balares area)", la, S["north_toponyms"]),
]
out = {}
for name, lost, known in jobs:
    r = significance(lost, known, n_null=50, seed=3, nulls=("trigram",))
    out[name] = r
    print(f"{name:62s} K={len(known):4d} real={r['real']:.3f} null={r['trigram']['null_mean']:.3f} "
          f"z={r['trigram']['z']:+.2f} p={r['trigram']['p']:.3f}", flush=True)
json.dump(out, open("stage4_results.json", "w"), indent=1)
