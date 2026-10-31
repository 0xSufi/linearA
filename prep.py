"""Tokenize the Linear A corpus (GORILA via lineara.xyz) and an English control into sign sequences."""
import json, re, random

SYL = re.compile(r"^(?:[A-Z]{1,2}[₂₃]?|\*\d+[A-Z]?)$")  # syllabograms incl. unread *NNN signs
NUM = re.compile(r"^\d+$")
FRAC = re.compile(r"[⁄/]|^[≈ ]")


def norm(tok):
    if NUM.match(tok):
        return "NUM"
    if FRAC.search(tok):
        return "FRAC"
    if tok == "\n":
        return "/"
    return tok


def is_damaged(tok):
    return any(ch in tok for ch in "[]?") or any(0x1076B <= ord(ch) <= 0x1077F or 0x10740 <= ord(ch) <= 0x10755 for ch in tok)


def linear_a():
    d = json.load(open("data/inscriptions.json"))
    seqs = []
    for name, v in d.items():
        toks = []
        for w in v.get("transliteratedWords", []):
            if not w.strip() and w != "\n":
                continue
            parts = [norm(p) for p in w.split("-") if p != ""]
            if not parts:
                continue
            if toks and toks[-1] != "/" and parts[0] != "/":
                toks.append("|")  # word boundary
            toks.extend("?" if is_damaged(p) else p for p in parts)
        while toks and toks[-1] in "/|":
            toks.pop()
        if toks:
            seqs.append({"name": name, "site": v.get("site"), "support": v.get("support"), "toks": toks})
    return seqs


def english(n_tokens, seed=0):
    """English control: letters as 'signs', space -> '|', sentences -> short 'inscriptions'."""
    t = open("data/english.txt", encoding="utf-8").read()
    t = t[t.find("Chapter I.]"):t.find("*** END OF")]
    t = re.sub(r"[^a-z.\s]", "", t.lower())
    sents = [re.sub(r"\s+", " ", s).strip() for s in t.split(".")]
    sents = [s for s in sents if len(s) > 3]
    random.Random(seed).shuffle(sents)
    seqs, n = [], 0
    for i, s in enumerate(sents):
        toks = ["|" if c == " " else c for c in s]
        seqs.append({"name": f"en{i}", "toks": toks})
        n += len(toks)
        if n >= n_tokens:
            break
    return seqs


if __name__ == "__main__":
    s = linear_a()
    toks = [t for x in s for t in x["toks"]]
    print(len(s), "inscriptions", len(toks), "tokens", len(set(toks)), "types")
    print("syllabic targets", sum(1 for t in toks if SYL.match(t)))
    print(s[0]["toks"])
