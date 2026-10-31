"""Fetch candidate lexicons from Wiktionary lemma categories (CC BY-SA). Polite: 1 request/sec, UA set.
Non-Latin titles are romanized from Unicode letter names (Old Italic, Lycian, Lydian, Carian) or from the
headword template's tr= parameter (cuneiform: Hittite, Luwian, Akkadian, Hurrian)."""
import json, re, sys, time, unicodedata, urllib.parse, urllib.request

API = "https://en.wiktionary.org/w/api.php"
UA = {"User-Agent": "LinearA-feasibility-study/0.1 (research; low volume)"}


def get(params):
    params = dict(params, format="json", formatversion=2)
    for attempt in range(6):
        try:
            req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.load(r)
            time.sleep(1.0)
            return d
        except Exception as e:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("wiktionary unavailable")


def members(cat, limit=4000):
    out, cont = [], {}
    while len(out) < limit:
        d = get(dict(action="query", list="categorymembers", cmtitle="Category:" + cat, cmlimit=500, cmnamespace=0, **cont))
        out += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            break
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}
    return out[:limit]


def tr_from_wikitext(titles, lang_header):
    """Pull tr= from the headword line in the language's section."""
    res = {}
    for i in range(0, len(titles), 50):
        d = get(dict(action="query", prop="revisions", rvprop="content", rvslots="main", titles="|".join(titles[i:i + 50])))
        for p in d["query"]["pages"]:
            try:
                txt = p["revisions"][0]["slots"]["main"]["content"]
            except (KeyError, IndexError):
                continue
            sec = txt.split("==" + lang_header + "==", 1)
            if len(sec) < 2:
                continue
            body = re.split(r"\n==[^=]", sec[1], 1)[0]
            head = re.search(r"\{\{(?:head\|[a-z-]+|[a-z-]+-(?:noun|verb|adj|adv|pron|proper noun|head))[^}]*\}\}", body)
            if not head:
                continue
            ts = re.search(r"\|\s*ts\s*=\s*([^|}]+)", head.group(0))
            tr = re.search(r"\|\s*tr\s*=\s*([^|}]+)", head.group(0))
            if ts:
                res[p["title"]] = ts.group(1).strip().strip("/").split("/")[0].strip()
            elif tr:
                w = tr.group(1).strip().replace("-", "")
                res[p["title"]] = re.sub(r"([aeiu])\1+", r"\1", w)  # collapse cuneiform plene spellings
    return res


NAMEMAP = {"BE": "b", "KE": "k", "DE": "d", "VE": "w", "ZE": "z", "HE": "h", "THE": "t", "KA": "k", "EL": "l", "EM": "m",
           "EN": "n", "ESH": "s", "PE": "p", "SHE": "s", "KU": "q", "ER": "r", "ES": "s", "TE": "t", "EKS": "ks", "PHE": "p",
           "KHE": "k", "EF": "p", "ERS": "r", "CHE": "k", "II": "i", "UU": "u", "ESS": "s", "BH": "b", "TH": "t", "MM": "m",
           "NN": "n", "KK": "k", "TT": "t", "AN": "a", "EN NASAL": "e", "AA": "a", "EE": "e", "OO": "o"}


def romanize_by_name(w):
    out = []
    for ch in w:
        n = unicodedata.name(ch, "")
        m = re.search(r"(?:OLD ITALIC|LYCIAN|LYDIAN|CARIAN) LETTER (.+)$", n)
        if m:
            nm = m.group(1).strip()
            out.append(NAMEMAP.get(nm, nm.split()[0][0].lower()))
        elif ch.isascii() and ch.isalpha():
            out.append(ch.lower())
    return "".join(out)


if __name__ == "__main__":
    plan = {
        # candidate relatives proposed in the literature
        "hittite": ("Hittite_lemmas", "Hittite", "tr"),
        "luwian": ("Luwian_lemmas", "Luwian", "tr"),
        "lycian": ("Lycian_lemmas", None, "name"),
        "lydian": ("Lydian_lemmas", None, "name"),
        "etruscan": ("Etruscan_lemmas", None, "name"),
        "hurrian": ("Hurrian_lemmas", "Hurrian", "tr"),
        "akkadian": ("Akkadian_lemmas", "Akkadian", "tr"),
        "basque": ("Basque_lemmas", None, "latin"),
        "pregreek": ("Ancient_Greek_terms_derived_from_substrate_languages", None, "greek"),
        # negative controls: CV-heavy languages with no conceivable link
        "hawaiian": ("Hawaiian_lemmas", None, "latin"),
        "maori": ("Māori_lemmas", None, "latin"),
    }
    only = sys.argv[1:] or list(plan)
    for name in only:
        cat, header, how = plan[name]
        t = members(cat, 3000)
        if how == "tr":
            m = tr_from_wikitext(t, header)
            words = list(m.values())
        elif how == "name":
            words = [romanize_by_name(x) for x in t]
        else:
            words = t
        json.dump(words, open(f"lex_{name}.json", "w"), ensure_ascii=False)
        print(name, len(t), "titles ->", len(words), "words; e.g.", words[:8], flush=True)
