# linearA.readme

A computational-linguistics research project exploring the undeciphered **Linear A** (Minoan) script. It combines a neural language model (GPT-2) with a hand-built comparative lexicon of candidate related and substrate languages ("anchors"), and runs a set of experiments whose results are written up in `REPORT.md` and `article.pdf`.

The work has two strands:

1. **Language-model experiments** over Linear A inscriptions, with English-text baselines, cross-validation folds, a "restore" (infilling/restoration) task, and a transfer-learning run.
2. **Anchor building** (`anchors/`) — assembling lexicons from possible related/substrate languages and matching them against Linear A / Linear B material through a staged pipeline, with a focused Sardinian / Paleo-Sardinian sub-study.

## Layout

### Top level
- `experiment.py` — main experiment driver.
- `prep.py` — data preparation.
- `rest.py` — the "restore" task runner (see `rest_*.log`, `rest_done.flag`).
- `transfer.py` — transfer-learning run (`transfer_progress.log`, `results_transfer.*`).
- `REPORT.md`, `article.pdf` — write-ups of the method and results.
- `progress.log`, `results.log` — run logs.
- Result files:
  - `results_en_x1.json`, `results_en_x10.json`, `results_en_x40.json` — English baselines at different scales.
  - `results_la_folds.json`, `results_la_restore.json` — Linear A cross-validation and restoration results.
  - `results_transfer.json` — transfer results.

### `data/`
- `LinearAInscriptions.js`, `inscriptions.json` — the Linear A inscription corpus.
- `english.txt` — baseline English text.
- `iberia_e_sardegna/`, `palaeohispanica_13_full.pdf`, `palaeohispanica_191.pdf` — reference literature on Iberian, Basque and Sardinian proto-/substrate languages.

### `gpt2/`, `hf/`
- `gpt2/config.json` — GPT-2 model configuration.
- `hf/hub/models--openai-community--gpt2/` — a Hugging Face cache of the `openai-community/gpt2` model (blobs, refs, locks) plus `hf/xet/` logs. The experiments load GPT-2 from here.

### `anchors/`
Comparative lexicon and matching pipeline.

- `lex_*.json` — per-language lexicons: Akkadian, Basque, Etruscan, Hawaiian, Hittite, Hurrian, Luwian, Lycian, Lydian, Māori, Paleo-Sardinian, Pre-Greek.
- `fetch_wikt.py` — fetches lexical data (Wiktionary).
- `matcher.py` — matching logic.
- Known-decipherment reference pairs, as cognate (`.cog`) and raw parallel files: `linear_b-greek.cog`, `linear_b-greek.names.cog`, `linear_b.el.raw`, `linear_b.minoan.raw`, `uga-heb.no_spe.cog`.
- Staged pipeline: `stage1_linearb.py` → `stage3_candidates.py` → `stage4_power.py` / `stage4_sardinia.py` / `stage4b.py`, with matching `stage*_results.json` / `stage4_power.json`.
- `README.md`, `REPORT_anchors.md` — notes specific to the anchor work.
- `sardinian/` and the loose `paleosardinian_*`, `sardinia_comuni_raw.json` files — a Sardinian / Paleo-Sardinian sub-study: scraped source pages (HTML), extracted toponym and plant-name lists, the `extract_pittau.py` extractor, and consolidated JSON lexicons (`pittau_*.json`, `paleosardinian_final.json`, `blog_substrate_words.json`).

## Running

The project is a set of Python 3 scripts run directly. The staged structure and file names suggest an order: prepare data (`prep.py`), build anchors (`anchors/` stages), then run the experiments (`experiment.py`, `rest.py`, `transfer.py`); results land in the `results_*.json` files and the logs. See `REPORT.md` and `anchors/REPORT_anchors.md` for the accompanying analysis.

The GPT-2 weights are already present in the local Hugging Face cache under `hf/`.

## Main dependencies

- **Python 3**
- **Hugging Face Transformers** with **GPT-2** (`openai-community/gpt2`), evidenced by `gpt2/config.json` and the `hf/hub` cache — and therefore a supporting deep-learning backend (e.g. PyTorch).
- Network access for `anchors/fetch_wikt.py` (Wiktionary) when rebuilding lexicons.

Exact package versions and command-line invocations are not captured in the file listing; consult the individual scripts.

---

*This README was generated from the repository's contents by [committer](https://github.com/) when the project was mirrored; it had none of its own. It describes the code as inferred from file structure, not from the author's own words.*
