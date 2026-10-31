"""Stage 3 - score candidate relatives of Minoan against Linear A, with calibration controls.
Every lexicon is scored against its own null lexicons (trigram + letter-shuffle); z > ~2 on both nulls
would be a signal. Linear B rows are calibration: Greek must light up, unrelated languages must not."""
import json, random, sys, re
sys.path.insert(0, "..")
from matcher import (significance, norm_latin, norm_greek, syllables_to_phon, linear_b_unicode_to_phon, VOW)

rng = random.Random(0)
CAP = 600


def clean(ws, min_len=3):
    ws = sorted({w for w in ws if w and len(w) >= min_len})
    return rng.sample(ws, CAP) if len(ws) > CAP else ws


def load_latin(name, **kw):
    raw = json.load(open(f"lex_{name}.json"))
    raw = [w for w in raw if w and not any(c in w for c in " /`-*") and not w.isupper()]
    return clean(norm_latin(w, **kw) for w in raw)


lex = {
    "Greek (Linear B cognates)": clean(norm_greek(x) for l in open("linear_b-greek.cog").readlines()[1:]
                                     for x in l.rstrip("\n").split("\t")[1].split("|") if x != "_"),
    "Pre-Greek substrate": clean(norm_greek(w) for w in json.load(open("lex_pregreek.json"))),
    "Hittite": load_latin("hittite"),
    "Luwian": load_latin("luwian"),
    "Lycian+Lydian": clean(norm_latin(w) for n in ("lycian", "lydian") for w in json.load(open(f"lex_{n}.json"))),
    "Etruscan": load_latin("etruscan"),
    "Basque": load_latin("basque", y_is="j"),
    "Paleo-Sardinian toponyms (proxy)": clean(w for w in json.load(open("lex_paleosardinian.json"))
                                             if w not in {"capoterra", "terralba", "monserrato", "serramanna", "turri", "serri", "serrenti"}),
    "Hebrew (consonantal)": clean((norm_latin(l.split("\t")[1].split("|")[0], y_is="j") for l in open("uga-heb.no_spe.cog").readlines()[1:]
                                  if l.split("\t")[1].strip() not in ("_", "")), 2),
    "CONTROL Hawaiian": load_latin("hawaiian"),
    "CONTROL Maori": load_latin("maori"),
}

# ---- lost sides ----
d = json.load(open("../data/inscriptions.json"))
la = set()
for v in d.values():
    for w in v.get("transliteratedWords", []):
        parts = w.split("-")
        if len(parts) >= 2:
            p = syllables_to_phon(parts)
            if p and len(p) >= 3:
                la.add(p)
la = sorted(la)
lb = sorted({p for l in open("linear_b-greek.names.cog").readlines()[1:] if (p := linear_b_unicode_to_phon(l.split("\t")[0]))})
lb700 = rng.sample(lb, min(700, len(lb)))
print("Linear A usable words:", len(la), "e.g.", la[:12], file=sys.stderr)


def consonantal(ws):
    return sorted({"".join(c for c in w if c not in VOW) for w in ws} - {""})


out = {}
jobs = [("Linear B", "Greek (Linear B cognates)"), ("Linear B", "CONTROL Hawaiian"), ("Linear B", "CONTROL Maori"),
        ("Linear B", "Etruscan")] + [("Linear A", k) for k in lex]
for side, name in jobs:
    lost = la if side == "Linear A" else lb700
    known = lex[name]
    if "consonantal" in name:
        lost, known = consonantal(lost), known
    r = significance(lost, known, n_null=30, seed=1)
    out[f"{side} vs {name}"] = r
    print(f"{side:8s} vs {name:34s} K={len(known):4d} real={r['real']:.3f}  "
          f"z_trigram={r['trigram']['z']:+.2f} (p={r['trigram']['p']:.3f})  z_shuffle={r['shuffle']['z']:+.2f} (p={r['shuffle']['p']:.3f})",
          file=sys.stderr, flush=True)
json.dump(out, open("stage3_results.json", "w"), indent=1)
