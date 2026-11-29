# Agentic hadith commentary pipeline

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24613143.svg)](https://doi.org/10.5281/zenodo.24613143)

Code, prompts, run manifests and evaluation scores for the paper "Reading over the Commentator's Shoulder: How AI Agents Derive and Use the Methods of Sunni and Shīʿī Ḥadīth Commentators" (DH2027).

The Study-Agent reads a commentary and writes a method file; the Query-Agent answers questions with that file and retrieval tools. Each agent is a LangGraph graph. RESULTS.md records the numbers reported in the paper and the known limits.

## Installation

With Python 3.11, from the repository root:

```sh
python -m pip install -e ".[dev]"
```

The core install includes camel-tools, which the Query-Agent uses to look up words by root. Without it the lexicon search falls back to surface forms and gives different results. The `ui` extra installs the local review interface (`scripts/serve_ui.py`).

The source corpora are not included. See [data/README.md](data/README.md) for each source and its expected path.

## Configuration

Set SAIA_API_KEY for GWDG SAIA or OPENROUTER_API_KEY for OpenRouter. Study scripts also use VLLM_BASE_URL, VLLM_API_KEY and VLLM_MODEL_ID; the matched launcher supports STUDY_ENDPOINT, STUDY_API_KEY and STUDY_MODEL. COMPANION_CONTACT optionally supplies the companion contact. See `.env.example` for the variable names; keep keys private.

## Tests

```sh
python -m pytest -q
```

Without the corpora, 72 tests that need source text are skipped; the rest run on short fixtures.

## Reproducing the paper

Obtain the data described in `data/README.md`, then run `scripts/run_parse.py` and `scripts/check_corpus.py` for parsing and sample selection. The remaining stages, in order:

```sh
python scripts/run_naive_batch.py --help
python scripts/run_segmentation.py --help
python scripts/run_study_graph.py --help
python scripts/run_control.py --help
python scripts/score_control.py --help
python scripts/run_inquiry.py --help
python scripts/run_question_set.py --help
```

slurm/study_matched.sbatch runs the naive, segmentation and study phases. run_control.py supports the shuffled control and `--matn-only`; score_control.py reads the control manifest to recover the pairing. run_inquiry.py runs the Query-Agent. `python scripts/score_release_tables.py` recomputes the RQ1 yields, the operation profiles and the human check from the released label files in `outputs/evaluation/`, without the corpora. Running the pipeline needs the source corpora, model access and substantial compute. Hosted model aliases can change.

## Seeds, prompts and manifests

The matched sample specifications are Nawawi 14:5:20260914, Cayni 12:5:20260914 and Mazandarani 5:12:20260914; scripts/check_corpus.py implements the selection. Control shuffling defaults to seed 20260821 in hermeneutics/control.py and scripts/run_control.py. scripts/build_isnad_sample.py uses seed 42; scripts/export_network_metrics.py uses 20260821.

hermeneutics/prompts.py defines the prompts and their hashes; hermeneutics/manifest.py builds the manifests, saved in outputs/runs/*/manifest.json. Every manifest records the git commit, prompt and corpus hashes, model and temperature. The control and matn-only manifests add the seed, sample specification and pairing; the study manifests do not record the sample specification, which is given above and in RESULTS.md. Query-Agent manifests (hermeneutics/inquiry_session.py) add the serving provider, route and quantisation. For this release, model paths on the cluster were replaced by model names (Hugging Face ID where one is public).

## Licences and data

Code is MIT licensed. Third-party texts are not covered by MIT. The OpenITI commentary, hadith, lexicon and rijāl sources have their own terms. The Qur'an manifest states Tanzil CC BY 3.0 with verbatim-copy and attribution conditions, and describes the separate Quranic Arabic Corpus morphology terms. Author-generated outputs are offered under CC BY 4.0 to the extent the author has rights; embedded source text remains under its own conditions.

The repository contains short excerpts from OpenITI digital editions for tests and examples only; see `data/README.md` for attribution.

## Citation

Cite the archived release: Muhammed Ragab, *hadith-commentary-agents: Code and Run Manifests for "Reading over the Commentator's Shoulder"*, version 1.0.2, Zenodo, 2026, https://doi.org/10.5281/zenodo.24613143 (this concept DOI always resolves to the latest version). CITATION.cff has the machine-readable record.

Cite the paper separately: Muhammed Ragab, "Reading over the Commentator's Shoulder: How AI Agents Derive and Use the Methods of Sunni and Shīʿī Ḥadīth Commentators," paper for DH2027.
