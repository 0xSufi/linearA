"""Extract place names that Massimo Pittau tags as 'sardiano o protosardo' (Proto-Sardinian / Nuragic) from his
open online toponymy of southern and northern Sardinia (pittau.it). Keeps the municipality so names can be split
by region (Ugas: Ilienses = southern plains + Barbagia; Corsi/Balares = north)."""
import re, json, unicodedata, collections

HEAD = re.compile(r"(?:^|;\s*)\s*([A-ZÁÀÉÈÍÓÒÚ][A-Za-zÀ-ÿ'’/\- ]{1,40}?)\s*(?:,\s*[a-z]{1,3}\s*,\s*)?\(([A-Z][^()]{1,60})\)")
TAG = re.compile(r"sardian|protosard", re.I)
LATIN = re.compile(r"\blat\.|latino|dal lat|deriva dal", re.I)

BARBAGIA = {"Aritzo", "Belvì", "Desulo", "Gadoni", "Meana Sardo", "Tonara", "Atzara", "Sorgono", "Ortueri", "Seulo", "Sadali",
            "Esterzili", "Seui", "Ussassai", "Gavoi", "Fonni", "Mamoiada", "Ollolai", "Olzai", "Ovodda", "Lodine", "Orgosolo",
            "Oliena", "Orani", "Sarule", "Austis", "Teti", "Tiana", "Ottana", "Orotelli", "Nuoro", "Dorgali"}


def phon(w):
    w = unicodedata.normalize("NFD", w.lower().replace("’", "").replace("'", ""))
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")
    w = w.split("/")[0].split()[0] if w.split() else ""
    for a, b in (("tz", "z"), ("ch", "k"), ("gh", "g"), ("c", "k"), ("x", "s"), ("y", "i"), ("v", "b"), ("ll", "ll")):
        w = w.replace(a, b)
    return re.sub(r"[^a-z]", "", w)


def extract(path):
    t = open(path).read()
    entries = re.split(r"\n\s*\n", t)
    out = []
    for e in entries:
        e1 = " ".join(e.split())
        if not TAG.search(e1[:600]):
            continue
        for m in HEAD.finditer(e1[:300]):
            name, place = m.group(1).strip(), m.group(2).strip()
            # skip heads whose own gloss is explicitly Latin-derived
            tail = e1[m.end():m.end() + 120]
            if LATIN.search(tail) and not TAG.search(tail):
                continue
            p = phon(name)
            if len(p) >= 3:
                out.append(dict(name=name, place=place, phon=p))
    return out


if __name__ == "__main__":
    res = {}
    for region, f in (("south", "top_sard_meridionale.txt"), ("north", "top_sard_settentrionale.txt")):
        res[region] = extract(f)
    allp = collections.Counter(e["place"].split("/")[0].strip() for r in res.values() for e in r)
    barb = [e for r in res.values() for e in r if e["place"].split("/")[0].strip() in BARBAGIA]
    lex = {
        "south": sorted({e["phon"] for e in res["south"]}),
        "north": sorted({e["phon"] for e in res["north"]}),
        "barbagia": sorted({e["phon"] for e in barb}),
    }
    lex["south+barbagia"] = sorted(set(lex["south"]) | set(lex["barbagia"]))
    lex["all"] = sorted(set(lex["south"]) | set(lex["north"]))
    json.dump(res, open("pittau_entries.json", "w"), ensure_ascii=False, indent=0)
    json.dump(lex, open("pittau_lexicons.json", "w"))
    for k, v in lex.items():
        print(k, len(v), v[:15])
    print("most frequent municipalities:", allp.most_common(12))


LIST = re.compile(r"(?:toponimi|nomi|vocaboli|appellativi)[^:.]{0,80}:\s*((?:[A-ZÁÀÉÈÍÓÒÚ][A-Za-zÀ-ÿ'’/\-]+(?:\s*\([^)]*\))?\s*[,;e]\s*)+[A-ZÁÀÉÈÍÓÒÚ][A-Za-zÀ-ÿ'’/\-]+)")


def extract_lists(path):
    t = open(path).read()
    out = []
    for e in re.split(r"\n\s*\n", t):
        e1 = " ".join(e.split())
        for s in re.split(r"(?<=[.;])\s", e1):
            if not TAG.search(s):
                continue
            for m in LIST.finditer(s):
                for nm in re.findall(r"[A-ZÁÀÉÈÍÓÒÚ][A-Za-zÀ-ÿ'’/\-]+", re.sub(r"\([^)]*\)", "", m.group(1))):
                    p = phon(nm)
                    if len(p) >= 3:
                        out.append(p)
    return out


if __name__ == "__main__":
    lex = json.load(open("pittau_lexicons.json"))
    for region, f in (("south", "top_sard_meridionale.txt"), ("north", "top_sard_settentrionale.txt")):
        extra = extract_lists(f)
        lex[region + "_ext"] = sorted(set(lex[region]) | set(extra))
        print(region, "listed examples:", len(set(extra)), "->", len(lex[region + "_ext"]), sorted(set(extra))[:25])
    lex["all_ext"] = sorted(set(lex["south_ext"]) | set(lex["north_ext"]))
    print("all_ext", len(lex["all_ext"]))
    json.dump(lex, open("pittau_lexicons.json", "w"))
