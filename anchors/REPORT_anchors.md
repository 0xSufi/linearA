# Pilot: can related ancient languages act as anchors for Linear A?

**Short answer: not with the lexicons that exist today.** The method works when its conditions are met. It
recovers Greek from Linear B automatically. But it needs about 400+ word lexicons that are dense in cognates,
and most proposed Minoan relatives are available only as 40–350-word lists. No candidate tested, including
Paleo-Sardinian, shows a signal above chance.

Scripts: `matcher.py` (sound-correspondence model plus the fake-lexicon test), `stage1_linearb.py` (known-answer
check), `stage3_candidates.py` (candidates), `fetch_wikt.py` (lexicons). Results are in `stage1_results.json` and
`stage3_results.json`.

## Method

- **Lost side:** script words romanized from their syllables (KU-RO → `kuro`). This gives 769 usable Linear A
  words (fully read, 2+ signs) and 700 Linear B words.
- **Known side:** a candidate lexicon mapped to the same 21-letter alphabet (diacritics stripped, aspirates
  collapsed).
- **Model:** a weighted edit distance whose sound correspondences are learned by hard-EM. It aligns each lost
  word to its closest known word and re-estimates substitution costs from the most confident 50%. This is a
  simplified version of Luo, Cao & Barzilay (2019).
- **Test:** the score is the mean cost of the best-matching 25% of lost words. The same pipeline runs on 30 fake
  lexicons sampled from a letter-trigram model of the candidate (same size, word lengths and sound patterns).
  z = (fake mean − real) / fake sd; z > 2 counts as a signal.

## Stage 1: known-answer check (Linear B → Greek)

| Greek lexicon size | z vs trigram fakes (3 random draws) | Detected? |
|---|---|---|
| 80 | −0.5, −1.5, −2.1 | no |
| 250 | −0.7, +0.7, −0.2 | no |
| 400 | +3.5, +3.5, +2.5 | yes in these 3 draws, but see the Stage 4b correction: 0/6 at 369 and 0/6 at 429 |
| 605 | +4.6, +6.4, +6.2 | **yes** |

Cognate retrieval with the full lexicon: **96%** of Linear B words get their true Greek cognate as the top
match, versus 79% with the untrained starting costs.

This is the best case: Linear B *is* Greek, and every lexicon word is a true cognate. A language that is only
*related* to Minoan, sampled from a general dictionary, would give a weaker signal. **Treat ~600 cognate-dense words as a
floor, not a target** (corrected from ~400 after Stage 4b).

## Stage 3: candidates vs Linear A

The sanity checks ran first. **Greek on Linear B is detected (z = +3.3). The unrelated control languages stay at
chance** (Hawaiian on Linear B +1.3, Māori on Linear B −1.6).

| Candidate (source) | Words | z vs trigram fakes | Enough words to detect a relative? |
|---|---|---|---|
| Greek (Linear B cognate set) | 600 | −1.1 | yes, and it's clearly **not** Greek (consistent with scholarship) |
| Pre-Greek substrate (Wiktionary) | 152 | −1.5 | no |
| Hittite (Wiktionary) | 351 | +1.0 | borderline |
| Luwian (Wiktionary) | 58 | −1.3 | no |
| Lycian + Lydian (Wiktionary) | 39 | −0.4 | no |
| Etruscan (Wiktionary) | 239 | −0.5 | no |
| Basque (Wiktionary) | 600 | −1.9 | yes, and no signal |
| **Paleo-Sardinian (proxy: pre-Latin-suffixed Sardinian place names + attested substrate forms)** | 50 | **+1.1** | **no** |
| Hebrew, consonants only (Luo et al. Ugaritic–Hebrew data) | 600 | −5.9 | lossy comparison; no signal |
| CONTROL Hawaiian | 600 | 0.0 | – |
| CONTROL Māori | 600 | +1.0 | – |

**Nothing is significant.** The two highest (Paleo-Sardinian +1.1 and Hittite +1.0) fall within the range of the
unrelated controls (Māori +1.0).

### What chance matching looks like

These are the "best matches" the model produced:

- Paleo-Sardinian: *dare, kura, kupi, mari, datu, kure* ↔ **mara** (all at cost 0.00)
- Hittite: *saru, tara, sira, taja* ↔ **sara**; *ari, aju, are, iza* ↔ **ara**
- Māori (unrelated control): *tane↔tana, tau↔tau, uta↔uta, daku↔raku*

In raw similarity, **Māori is the closest language to Linear A of all those tested** (mean best cost 0.061).
The reason is that both languages build words from open consonant–vowel syllables. Hand-compiled lists of
Minoan "cognates" in any language are therefore expected by chance, and are not evidence.

### Method lessons

1. **The letter-shuffle baseline is invalid for consonant–vowel languages.** It flagged Māori (z = +5.6) and
   Hawaiian (+4.7) as "related" to Linear A and Linear B, because shuffling destroys consonant–vowel structure.
   Only fake lexicons that preserve sound patterns are fair.
2. **Flexible sound-mapping models collapse on small lexicons.** EM learned that nearly any consonant can map to
   `m` or `s`. The fake-lexicon test absorbs this, but it costs statistical power. A stricter model (near
   one-to-one sound mappings, as in Luo et al.'s minimum-cost-flow formulation) is the obvious upgrade.


## Stage 4: Paleo-Sardinian with a real lexicon (`stage4_sardinia.py`, `stage4_power.py`)

The first Paleo-Sardinian test used a weak 50-word stand-in. This one uses **369 words**, drawn from Massimo
Pittau's open online toponymy of Sardinia plus substrate common nouns (`sardinian/extract_pittau.py`):

| Part | Words | Source |
|---|---|---|
| Southern place names (Ugas's Ilienses area: southern plains, Ogliastra, Barbagia) | 118 | names Pittau tags *sardiano o protosardo* in *Toponimi della Sardegna Meridionale*, plus examples listed in the same entries |
| Northern place names (Corsi/Balares area) | 134 | same, from *Toponimi della Sardegna Settentrionale* |
| Substrate common nouns (*alikukku* "pebbles", *irrussu* "boar", *nurre* "stone enclosure", *karba* "branch"…) | 121 | perpendiculum.blogspot "Paleosardo ricostruito" headwords, Pittau's *Nomi di piante protosardi*, forms cited on Wikipedia |

Results (trigram fakes only, 50 per run):

| Test | Words | z | p |
|---|---|---|---|
| **Positive control:** Linear B vs Greek at the same size | 369 | −0.66 | 0.82 |
| Negative control: Linear A vs Māori at the same size | 369 | −2.25 | 0.98 |
| Linear A vs Paleo-Sardinian, all | 369 | **+1.32** | 0.12 |
| Linear A vs substrate common nouns | 121 | −0.44 | 0.67 |
| Linear A vs **south** place names (Ilienses area) | 118 | +0.20 | 0.43 |
| Linear A vs **north** place names (Corsi/Balares area) | 134 | −1.05 | 0.88 |

Power check (6 repeats at 369 words):

| Run | Mean z | Runs with z > 2 |
|---|---|---|
| Greek on Linear B (true relation) | −1.20 | **0/6** — the method is blind at this size |
| Māori on Linear A (unrelated) | +0.45 | **1/6** (one run hit z = +2.83) — false positives happen |
| Paleo-Sardinian on Linear A | +1.39 | 0/6 |

**Reading:** the Paleo-Sardinian score is the highest of any candidate, but it can't be told apart from chance.
At this lexicon size the method misses a certain relationship (Greek) and occasionally flags an impossible one
(Māori). The south-vs-north ordering (+0.20 vs −1.05) points the way Ugas's Ilienses hypothesis would predict,
but both sets are ~120 words, far below the detection floor, so the difference carries no weight. **Verdict:
inconclusive. Not supported, not ruled out.**

**What would make the Sardinian test decisive**

- **600–1,000+ words, curated.** The obvious sources are Wagner's *Dizionario Etimologico Sardo*, Blasco
  Ferrer's *Paleosardo* (2010, ~1,000 microtoponyms analysed; De Gruyter, so it needs a licensed copy), Paulis's
  *I nomi di luogo in Sardegna*, and the full Pittau toponymy (he reports ~20–25k names studied; only the
  explicitly tagged ones were used here).
- **Variant spellings merged** (*golori / goloriqe / golorike…*), so the lexicon counts distinct words.
- **Latin-rooted names with substrate suffixes removed.**
- **The same regional split, repeated at that size.** A south/Barbagia advantage that holds up against fake
  lexicons would be the first quantitative evidence bearing on Ugas's hypothesis.

### Stage 4b: adding Blasco Ferrer (2013) and resampling the lexicon (`stage4b.py`)

Blasco Ferrer, "Paleosardo: un nuevo Stammbaum", *Palaeohispanica* 13 (2013) 49–63 (open access), adds 63
forms: roots such as *aran, baso/maso, dur/lur, kor/gorri, mele/nele, otz, ur, ola, orri, ninin, kere*, and
place names such as *Kerémule, Barúmini, Ninieri, Urbara, Golosti, Ospile, Ilune, Aranake, Masiloghi*. That
brings the lexicon to 429 words. In each run the Sardinian lexicon was resampled (90%) exactly as the controls
were, so all three rows carry comparable uncertainty.

| 6 runs at 429 words | z per run | Mean | Runs with z > 2 |
|---|---|---|---|
| Greek on Linear B (true relation) | +0.25, −0.33, −1.18, −0.71, −0.62, −0.11 | −0.45 | 0/6 |
| Māori on Linear A (unrelated) | −1.83, +0.09, −0.86, −0.43, −0.78, −0.92 | −0.79 | 0/6 |
| **Paleo-Sardinian on Linear A** | −2.05, −1.79, −0.45, −0.03, −0.65, +0.06 | **−0.82** | 0/6 |

**The earlier +1.4 was an artifact of scoring one fixed lexicon.** Once the lexicon is resampled, Paleo-Sardinian
behaves exactly like the unrelated control.

**Correction to Stage 1: the detection floor is ~600, not ~400.** Greek on Linear B was missed in 0/6 runs at
429 and 0/6 at 369. The 3/3 detections at 400 in Stage 1 were probably favourable draws. The only consistent
detections came at 600–605 words.

**How Blasco Ferrer's own thesis bears on this.** He argues that Paleo-Sardinian is a branch of Proto-Basque, and
his "Método contra azar" section makes the same point this pilot tests: lookalike words alone prove nothing (his
example is Japanese / Basque / Paleo-Sardinian *toki*). Basque shows no signal against Linear A (Stage 3,
z = −1.9). If he is right, that is weak indirect evidence against a close Minoan–Paleo-Sardinian link. Ugas's
Ilienses hypothesis would need the Ilienses' language to differ from the Basque-like substrate Blasco Ferrer
reconstructs. That is possible, since Ugas proposes several languages on the island, but it is untested.

## On Sardinia specifically

- **Nuragic / pre-Nuragic symbols:** there is no accepted Nuragic writing system or agreed corpus of signs.
  Published "Nuragic script" readings are disputed. A sign-shape comparison would have nothing reliable to
  compare against, and with ~90 simple syllabic sign shapes, visual resemblances arise by chance even more easily
  than word resemblances.
- **Paleo-Sardinian language:** known only from substrate words and place names. The best-known scholarly
  hypotheses link it to Basque/Iberian (Blasco Ferrer), and one archaeologist (Ugas) suggested that the Ilienses
  spoke something "similar to Minoan". Stages 4/4b retested with 369–429 words: no signal distinguishable from an unrelated control (see above).
- **A genuine material link:** Cypro-Minoan marks on copper oxhide ingots found in Sardinia show Aegean–Sardinian
  contact. They are trade marks, not text, so they give no linguistic signal.

## What would make this approach work

1. **Bigger, curated lexicons.** Paleo-Sardinian (Wagner's etymological dictionary, Paulis's place names),
   Hurrian, Luwian (the eDiAna project) and Pre-Greek (Beekes) each need to reach 500–1,000 words, with
   phonological transcriptions, not dictionary spellings.
2. **Anchor-constrained sound mappings.** Fix correspondences using Linear A/B place names shared with Greek,
   then test whether they predict *other* matches (held-out validation).
3. **A stricter matcher** with near one-to-one sound mappings (Luo et al. 2019).
4. **Pre-registration.** Choose candidates, lexicons and thresholds before looking at Linear A results. This
   pilot looked at a dozen candidates, so a single z ≈ 2 would itself be expected by chance.

## Caveats

- Wiktionary lexicons are small and uneven; Lycian and Lydian romanization via Unicode letter names is
  approximate.
- The Hebrew test compared consonants only, so it is weak.
- The Paleo-Sardinian proxy mixes true substrate names with Latin-rooted names that carry substrate suffixes.
- This is a pilot. Null results mean "no detectable signal with this data and this method", not "not related".
