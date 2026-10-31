# Can an LLM be trained on Linear A?

**Verdict: no, not in any meaningful sense of "LLM".** The whole surviving corpus is about four orders
of magnitude too small to train even GPT-2 small, and the script is undeciphered, so meaning can't be
supervised or checked. What does work is a small statistical model of sign sequences. It is useful for
restoring damaged signs and suggesting readings. It is not a language model that "knows" Minoan.

Everything below was measured on this machine (`experiment.py`, `transfer.py`, `rest.py`). The corpus is
GORILA as digitized by lineara.xyz (`data/LinearAInscriptions.js`).

## 1. How much Linear A exists

| Quantity | Value |
|---|---|
| Inscriptions | 1,721 (1,711 non-empty) |
| All glyphs (signs + numerals + dividers) | ~11,100 |
| Tokens after sign-level tokenization (`prep.py`) | 13,777 |
| **Syllabic sign tokens (the actual linguistic content)** | **5,558** |
| Word tokens / distinct words | 1,348 / 967 multi-sign words |
| Words seen only once (hapax) | 84% |
| Inscriptions with ≤ 5 glyphs | 72% (median is 1 glyph) |
| Raw UTF-8 text | 46 KB |

Most of the corpus is Haghia Triada accounting: nodules, tablets, lists of names or commodities with
numbers. The most frequent word is KU-RO ("total"), which appears 37 times.

**Scale comparison.** GPT-2 (124M params) was trained on ~10B tokens and a 2024-class LLM on ~15T. The
Chinchilla rule of ~20 tokens per parameter gives a compute-optimal Linear A model of **~700 parameters**.
The corpus is ~10⁶× smaller than GPT-2's data and ~10⁹× smaller than a modern LLM's. New finds add a
few dozen inscriptions per decade, so this gap will not close.

## 2. What a model can learn from it (5-fold CV, held-out inscriptions)

Metric: next-sign prediction on held-out **syllabic** signs. "Gain" is the share of unigram uncertainty
the model removes (1 − H_model / H_unigram), which makes different scripts comparable.

| Model | Linear A bits/sign | Linear A gain | top-5 acc |
|---|---|---|---|
| Unigram | 7.21 | 0 | – |
| 2-gram | 6.46 | 10.4% | 30.5% |
| **3-gram** | **6.40** | **11.3%** | **35.1%** |
| 4-gram | 6.58 | 8.8% (overfits) | 35.1% |
| Transformer 28k params | 6.54 | 9.4% | 23.8% |
| Transformer 130k params | 6.43 | 10.9% | 29.2% |
| Transformer 853k params | 6.72 | 6.9% (overfits) | 28.9% |
| GPT-2 124M, random init | 6.53 | 9.5% | 22.5% |
| **GPT-2 124M, English-pretrained, fine-tuned** | **6.34** | **12.1%** | 31.7% |

**English control, same size (13.8k letters, same pipeline):** the 4-gram removes **32%** of uncertainty
and the 130k transformer 15%. At 40× the size, the 4-gram reaches 49% and the 818k transformer 34%. So
the pipeline itself works: English at the same size yields ~3× more structure than Linear A does.

**Learning curve (Linear A, subsampled).** Best gain is 3% at 25% of the corpus, 7.5% at 50% and 11% at
100%. The models are still data-starved, and the curve says more data would help, but there is no more
data to add.

**Takeaways**
- A transformer never clearly beats a 3-gram on Linear A. Adding capacity makes it worse. This is the
  textbook signature of a data-limited regime, not a compute-limited one.
- English pretraining helps a little: 6.34 vs 6.53 bits and 2× top-1 accuracy. Generic sequence priors
  transfer; linguistic knowledge can't, because the language is unknown.

## 3. The useful task: restoring damaged signs

Hide one syllabic sign in a held-out inscription and rank all 176 candidate signs, using context on both
sides (fold 0, 600 items):

| Method | top-1 | top-5 | top-10 |
|---|---|---|---|
| Sign frequency | 4.7% | 22.7% | 37.5% |
| **3-gram** | **27.7%** | **50.8%** | **59.2%** |
| Transformer 130k | 14.3% | 39.7% | 54.3% |

For English letters at equal size, the 3-gram restores 62% at top-1 out of 26 candidates. Top-5
restoration of about 50% for Linear A is a real tool for epigraphers, in the spirit of DeepMind's Ithaca
for Greek. It works mostly because the corpus is formulaic (KU-RO, the libation formula
A-TA-I-*301-WA-JA, recurring names).

## 4. Why "an LLM on Linear A" fails beyond data size

1. **No semantics to learn or check.** The language is undeciphered. There are no translations,
   instructions, dialogues or bilinguals, so nothing supports instruction tuning or evaluation of meaning.
   A model can only learn *distribution*, and even that barely.
2. **Genre is narrow.** The corpus is overwhelmingly administrative lists, so a model trained on it learns
   the format of accounting tablets.
3. **Synthetic data can't help.** Generating "more Linear A" from a model trained on 5.6k signs only
   echoes that model's own biases, and there is no ground truth to filter it against.
4. **Tokenization is already at its limit.** About 90 syllabograms plus logograms is a fine vocabulary.
   The problem is how many tokens exist, not how they're split.

## 5. What *is* feasible

| Goal | Feasible? | How |
|---|---|---|
| Train a Linear A-only LLM (GPT-style, generative, "speaks Minoan") | ✗ | ~10⁶–10⁹× too little data; no semantics |
| Restore damaged/missing signs | ✓ | n-gram or small model; ~50% top-5 today |
| Word segmentation, scribe/site attribution, anomaly flagging | ✓ | small classifiers on 1.7k inscriptions |
| Add Linear A as extra tokens to a pretrained LLM | ✓ (modest) | measured +2 pts gain vs random init |
| Use Linear B / Cypro-Minoan / Cypriot syllabary as related-script transfer | ~ | Linear B values are the phonetic basis for transliteration; worth testing |
| Decipherment-assist (cognate search vs candidate languages, à la Luo et al. 2019 for Linear B/Ugaritic) | ~ research | needs a hypothesized relative language; results unverifiable |
| Use an existing general LLM *about* Linear A (literature, hypotheses, tooling) | ✓ | this is where LLMs help most |

## Caveats

- English was tokenized as letters (26 candidates) and Linear A as signs (~90–176 candidates), so raw
  bits aren't comparable across scripts. Use "gain".
- The transformer at English ×40 was capped at 4k steps and is undertrained. That does not affect the
  Linear A conclusions, which sit in the opposite (overfitting) regime.
- A random split by inscription lets recurring formulae appear in both train and test, which is
  optimistic for restoration.
- The corpus is one digitization of GORILA, with numerals collapsed to NUM/FRAC and damaged signs to `?`.

## 6. Follow-up pilot: related languages as anchors (see `anchors/REPORT_anchors.md`)

- **The known-answer check passes:** the matcher finds Greek in Linear B (z up to +6.4, 96% cognate
  retrieval), but only with ≥ ~600 cognate-dense lexicon words (corrected from ~400). At 80–250 words it is blind.
- **No candidate shows a signal against Linear A:** Greek, Pre-Greek, Hittite, Luwian, Lycian/Lydian,
  Etruscan, Basque, Paleo-Sardinian (a place-name proxy) and Hebrew were all tested. Unrelated consonant–vowel
  control languages (Hawaiian, Māori) score just as "close", and Māori is the rawest lookalike of all.
- **The bottleneck has moved.** It isn't the model; it's curated lexicons of ~500–1,000 words for the candidate
  relatives. That's philology work that has to come before ML.

- **Paleo-Sardinian retest** with 429 words (Pittau place names, substrate common nouns, Blasco Ferrer 2013): mean z −0.82, the same as the unrelated Māori control (−0.79). No signal.
