"""Second stage: Linear A restoration (fold 0, best GPT config) + English size-matched controls."""
import json, sys, experiment as E
from prep import linear_a, english

stage = sys.argv[1]
la = linear_a()
N = sum(len(s["toks"]) for s in la)
if stage == "restore":
    E_folds = E.folds
    E.folds = lambda seqs, k=5, seed=0: [next(iter(E_folds(seqs, 5, seed)))]  # fold 0 only
    out = E.run(la, "la", [(64, 2)], restore=True, tag="LArestore")
    json.dump(out, open("results_la_restore.json", "w"), indent=1, default=float)
else:
    mult = int(stage)
    out = E.run(english(N * mult), "en", [(32, 1), (64, 2), (128, 4)], restore=(mult == 1), tag=f"EN{mult}")
    json.dump(out, open(f"results_en_x{mult}.json", "w"), indent=1, default=float)
print(json.dumps(out, default=float))
