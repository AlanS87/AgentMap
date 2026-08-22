# AgentMap — Reference Implementation

This repository implements **AgentMap**, the multi-agent LLM framework
for **Hybrid Ontology Matching (HOM)** described in the paper: given a
source concept, jointly discover whether it has an *equivalent*
concept in the target ontology or, failing that, its most specific
*subsumer* — combining semantic retrieval, hierarchy-aware search, and
collaborative multi-agent LLM reasoning.

This document is written to be read, not just run: it walks through
the architecture, what each module is responsible for, and how a
single source concept flows through the whole system end to end.
Setup/run instructions are at the bottom for anyone who does want to
execute it.

The two files this pipeline starts from — the target ontology
(`stage1_candidates.tgt_owl_path`) and the test table
(`project.reference_table_path`) — are produced by `../benchmark/`;
see that directory's `README.md` for how the HOM benchmark itself is
constructed.

## Architecture overview

The implementation mirrors the paper's Figure 1 exactly, as four
stages that hand off to each other through a `manifest.json` file
rather than through in-memory state or hardcoded paths:

```
┌─────────────────────────────┐
│ Stage 1 — Data Preprocessing │   toolkit/
│ and Candidate Retrieval      │   → concept cards, embeddings,
│                               │     taxonomy index, candidate pool C+
└───────────────┬───────────────┘
                │ manifest.json (resource + candidate paths)
                ▼
┌───────────────────────────────┐
│ Stage 2 — Agent-Based          │   agents/  +  pipeline/stage2_*.py
│ Reasoning                      │   → equivalence-first prediction
│ (AgentES / AgentEV / AgentSD)  │
└───────────────┬───────────────┘
                │ raw predictions (pred_iri, pred_relation, full trace)
                ▼
┌─────────────────────────────┐
│ Stage 3 — Lexical Matching   │   pipeline/stage3_*.py
│ and Conflict Resolution      │   → exact-match safeguard +
│                               │     rule-based / LLM-arbitrated merge
└───────────────┬───────────────┘
                │ final predictions (final_iri, final_relation)
                ▼
┌─────────────────────────────┐
│ Evaluation                   │   evaluation/evaluate.py
│ (the only stage that reads   │   → Overall / Eqv / Sub accuracy,
│  gold labels)                │     precision/recall, diagnostics
└─────────────────────────────┘
```

Stages 1–3 never see gold `TgtEntity` / `relation` labels — only
`evaluation/evaluate.py` does. `predict_one_case()` in
`pipeline/stage2_agent_reasoning.py` has no gold parameter in its
signature (see `tests/test_stage2_logic.py::test_no_predictions_leak_gold_information`).

## Module-by-module walkthrough

### `toolkit/` — Stage 1: Data Preprocessing and Candidate Retrieval

- **`build_concept_cards.py`** — Loads an OWL ontology (via DeepOnto)
  and, for every class, extracts a *concept card*: `label`, `synonyms`
  (matched against a fixed list of common synonym/altLabel annotation
  IRIs — `oboInOwl#hasExactSynonym`, SKOS `altLabel`, NCIt `P90`,
  etc.), and up to `MAX_PARENT_LABELS`/`MAX_CHILD_LABELS` immediate
  parent/child labels for local context. Falls back to parsing a
  human-readable label out of the IRI itself when no `rdfs:label` is
  present. Produces two files per ontology: a full `*_concept_cards.json`
  and a lightweight `*_global_index.json` (`row_id ↔ concept_iri`
  mapping used to align concepts with embedding matrix rows).

- **`build_embeddings.py`** — Turns each concept card into a single
  text string (configurable which fields go in — `label`, `synonyms`,
  `parents`, `children`, `definition`) and encodes it into a dense
  vector. Two interchangeable backends behind one interface
  (`BaseEmbedder`): `SentenceTransformerEmbedder` (any local
  `sentence-transformers/...` model) or `OpenAIEmbedder` (any
  `openai/...` model, with retry/backoff on the API calls). Backend is
  auto-selected from the model name prefix.

- **`build_taxonomy_index.py`** — Walks the whole target ontology once
  and builds a flat `{concept_iri: {parents, children, siblings}}`
  index. This is what lets AgentEV and AgentSD do hierarchy-aware
  local search (`p*`, `ch*` selection; upward parent expansion)
  without re-querying the ontology reasoner on every LLM call.

- **`global_retriever.py`** — `GlobalRetriever` wraps a FAISS index
  (flat / IVF / HNSW, configurable) over the target ontology's
  embeddings and returns, for each source concept, its top-k nearest
  target concepts by cosine similarity (vectors are L2-normalized, so
  inner product = cosine similarity). This is the paper's candidate
  set construction step — see "Candidate pool sizing" below for how
  the *single* retrieval call here feeds both Agent reasoning (small
  `C0`) and lexical matching (larger `C+`).

### `agents/` — Stage 2: Agent-Based Reasoning

All four agents share one thing structurally: a `Source` (the query
concept) and a list of `Candidate`s (target concepts, each given a
short id `c1, c2, ...` so the LLM can answer with an id instead of
repeating text), a `Reasoning:` / `Selected:` prompt format, and a
retry-once-on-unparseable-output loop. That shared machinery lives in
one place:

- **`base_agent.py`** — `BaseSelectorAgent`: builds the prompt payload,
  calls the LLM through a LangChain `ChatPromptTemplate | ChatOpenAI |
  StrOutputParser` chain, parses `Reasoning:`/`Selected:` out of the
  raw text, and retries once with a repair prompt if parsing fails.
  Subclasses only need to set: the two prompt strings, whether `NONE`
  is an acceptable answer, and what `decision` string to report for a
  `NONE` vs. a real selection. This is the only place the four agent
  behaviors could silently diverge from each other, so it's covered
  directly by `tests/test_agents.py` (repair-on-garbled-output,
  explicit-NONE short-circuit, and NONE-not-allowed-forces-a-real-answer).

- **`agent_es.py` — AgentES (Equivalence Screening).**
  Given the source concept and the initial candidate set `C0`, decides
  whether any candidate is a valid equivalent concept, or `NONE`.

- **`agent_ev.py` — AgentEV (Equivalence Verification).**
  Only invoked if AgentES found a candidate. `pipeline/stage2_agent_reasoning.py::build_local_neighbourhood`
  retrieves that candidate's most-similar parent and most-similar
  child (by embedding cosine similarity, using the taxonomy index) to
  form the refined set `Cref = {ĉt, p*, ch*}`; AgentEV picks the
  single best match from that small set — this is what lets AgentMap
  correct AgentES picking a too-broad or too-narrow concept.

- **`agent_sd_iterative.py` — AgentSD, iterative search step.** Only
  reached if AgentES found nothing. Given the current candidate pool
  `Ci`, chooses the nearest broader candidate or `NONE`. On `NONE`, the
  caller (`run_subsumption_pipeline` in `pipeline/stage2_agent_reasoning.py`)
  expands `Ci` to `Ci+1 = Parents(Ci)` and calls this agent again, up
  to `sub_max_calls` rounds (paper's `d_max`).

- **`agent_sd_fallback.py` — AgentSD, fallback step.** If no round
  ever returns a valid `DIRECT_SUBSUMPTION`, this is called exactly
  once over the *union* of every candidate seen across all rounds
  (`C0 ∪ C1 ∪ ... ∪ C_dmax`, computed by `collect_sub_fallback_iris`).
  Unlike the iterative step, `NONE` is not an option — it must commit
  to the best available broader candidate. The iterative step's own
  `DIRECT_SUBSUMPTION` answer is accepted immediately when it occurs;
  the fallback step is only reached when every round returned `NONE`.

### `pipeline/` — orchestration

- **`config.py`** — Single source of truth for the YAML schema
  (`ProjectConfig`, `Stage1Config`, `Stage2Config`, `Stage3Config`,
  `EvaluationConfig` dataclasses) and for the `manifest.json`
  read/write helpers that chain stages together. Validates that
  `stage2.top_k_agent` / `stage3.top_k_exact` don't exceed
  `stage1.retrieval_pool_size` at load time, before any expensive work
  starts.

- **`stage1_prepare_candidates.py`** — Runs the four `toolkit/` steps
  in order for the src/tgt ontology pair, then retrieves a *single*
  large candidate pool (`retrieval_pool_size`, the paper's `C+`) for
  every source concept named in the reference table's `SrcEntity`
  column. Writes every resource path
  produced to `manifest.json`.

- **`stage2_agent_reasoning.py`** — For each source concept, slices the
  top `top_k_agent` candidates out of Stage 1's pool (the paper's
  `C0`), and implements the equivalence-first routing: try
  `run_equivalence_pipeline` (AgentES → maybe AgentEV) first; only if
  that finds nothing, try `run_subsumption_pipeline` (AgentSD
  iterative → maybe fallback). Multithreaded across source concepts
  (`ThreadPoolExecutor`). Output is a flat prediction per concept plus
  the full per-agent decision trace (useful for the diagnostics in
  `evaluation/evaluate.py`, and for manually inspecting *why* a
  particular prediction was made).

- **`stage3_lexical_conflict.py`** — For each Stage 2 prediction, slices
  the top `top_k_exact` candidates from the *same* Stage 1 pool (the
  paper's `C+`), checks for an exact label/synonym match
  (`run_exact_match_for_one_src`), and reconciles the two signals with
  `merge_one_prediction` — implementing the five-case rule table from
  the paper's Conflict Resolution section verbatim (kept-as-is,
  exact-fills-empty, exact-overrides-subsumption,
  agreed-equivalence-kept, and disagreeing-equivalence →
  LLM arbitration between the two candidate concepts).

- **`run_pipeline.py`** — Thin one-command orchestrator: runs whichever
  of Stage 1 / 2 / 3 / evaluation are enabled, in order, from one YAML
  config.

### `evaluation/evaluate.py`

The only module that reads `TgtEntity` / `relation` from the reference
table. `compute_basic_metrics` reproduces the paper's headline numbers
(Overall / equivalence-subset / subsumption-subset accuracy, plus
equivalence precision/recall/F1) and works identically on either
Stage 2's raw predictions or Stage 3's final predictions — so you can
score both and read off exactly how much Stage 3's lexical safeguard
changed the result. `compute_agent_diagnostics` additionally breaks
down, for Stage 2's output: how often AgentES alone was already
correct, how often AgentEV's granularity refinement *helped* vs.
*hurt* relative to AgentES alone, and which subsumption search round
(1 / 2 / ... / fallback) each correct answer was actually found in.

## Following one concept through the whole pipeline

Concretely, for one source concept `cs`:

1. **Stage 1** encodes `cs`'s card text and retrieves its top-30 (say)
   most similar target concepts by embedding cosine similarity → this
   is the row stored in `retrieval/candidates.tsv`.
2. **Stage 2** takes the top 5 of those 30 and shows them to **AgentES**.
   - If AgentES picks one: its most-similar parent/child are added,
     **AgentEV** picks the final target from that 3-concept set →
     `(cs, target, equivalence)`.
   - If AgentES says `NONE`: **AgentSD** searches upward through the
     taxonomy (parents, then grandparents, ...) until it finds a valid
     subsumer or exhausts `sub_max_calls` rounds, at which point the
     **fallback** agent commits to the best candidate seen across every
     round → `(cs, target, subsumption)`.
3. **Stage 3** takes the top 20 of the same 30 candidates and checks
   for an exact label/synonym match. If one exists and disagrees with
   Stage 2's prediction, the merge rules in `merge_one_prediction`
   decide the final answer — including, for the one genuinely
   ambiguous case (both sides predict equivalence but to different
   targets), a dedicated LLM arbitration call between exactly those two
   candidates.
4. **Evaluation** joins the final `(cs, target, relation)` prediction
   against the reference table's `(cs, gold_target, gold_relation)` row
   to determine correctness.

## Candidate pool sizing (`C0` vs. `C+`)

Stage 1 retrieves one candidate pool of size `retrieval_pool_size`
per source concept. Stage 2 and Stage 3 each take a smaller top-k
*slice* of that same pool (`top_k_agent` for Agent reasoning — the
paper's `C0` — and `top_k_exact` for lexical matching — the paper's
`C+`) rather than issuing separate retrieval calls with different `k`
values. Retrieval therefore runs exactly once per source concept, and
`stage2.top_k_agent` / `stage3.top_k_exact` are validated against
`stage1.retrieval_pool_size` at config-load time (`pipeline/config.py`)
so a misconfigured slice size fails fast instead of silently truncating.

## Traditional equivalence-only OM matching

The paper's own experiments run AgentMap on the HOM benchmark — a
fixed test table with both equivalence and subsumption rows (see
`../benchmark/`). The same code also supports the more conventional
OM setup: two full ontologies, equivalence matching only, every source
concept considered rather than a pre-selected test list. Two config
switches control this — see `configs/equivalence_only.example.yaml`:

- **`project.exhaustive_src: true`** — Stage 1 retrieves candidates for
  every concept in the source ontology instead of only the
  `SrcEntity` column of `reference_table_path`. `reference_table_path`
  itself becomes optional: omit it for pure inference, or provide one
  (with `relation` always `"equivalence"`) to score the output.
- **`stage2_agent_reasoning.enable_subsumption: false`** — AgentSD
  never runs. A source concept AgentES/AgentEV doesn't resolve is
  recorded as unmatched rather than searched for a broader subsumer.

Scoring this mode's output needs a different metric than the
benchmark's `compute_basic_metrics`: `evaluation/evaluate.py` also
computes `compute_equivalence_alignment_metrics`, the usual OM-style
precision/recall/F1 over the full predicted alignment — a prediction
for a source concept absent from the reference table counts as a false
positive here, rather than being skipped as `compute_basic_metrics`
does. Both `evaluate_stage2` and `evaluate_stage3` report both metrics
side by side, so this doesn't need a separate evaluation entry point.

## Reproducibility notes

- **No LLM client is created at import time.** `llms/llm_factory.py`
  only builds (and caches) a client the first time `make_llm(llm_key)`
  is actually called, so importing any module in this package doesn't
  require a running model server.
- **The exact prompts used by AgentES/AgentEV/AgentSD** (`agents/agent_*.py`) match
  the ones listed in the paper's Appendix verbatim.
- All file paths in `configs/pipeline.example.yaml` are relative and
  contain no machine- or user-specific information.

## Tests

`tests/` covers the control-flow logic described above (equivalence-first
routing, subsumption round expansion + fallback, all five lexical
merge rules, metric computation, and the JVM-initialization-order fix
in `toolkit/`) with every LLM call monkeypatched, so it runs without a
model server or the heavier optional dependencies installed:

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

## Setup & running

**Requirements:** Python 3.10+, and Java 11+ (only needed for Stage 1 —
DeepOnto starts its own JVM).

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
conda activate agentmap
python check_environment.py           # verifies Python/Java/package versions
```

Any `vllm`-provider `llm_key` (see `llms/llm_config.py`) needs a vLLM
server already running (`vllm serve <model> --port 8000`); any
`openai` provider needs `OPENAI_API_KEY` set.

Copy `configs/pipeline.example.yaml`, point it at your own ontologies
and reference table, then:

```bash
python -m pipeline.run_pipeline --config configs/my_task.yaml
```

or run/re-run stages individually:

```bash
python -m pipeline.stage1_prepare_candidates --config configs/my_task.yaml
python -m pipeline.stage2_agent_reasoning   --config configs/my_task.yaml
python -m pipeline.stage3_lexical_conflict  --config configs/my_task.yaml
python -m evaluation.evaluate --config configs/my_task.yaml --which both
```

## Repository layout

```
environment.yml                 Conda environment (Python + Java + pip requirements)
requirements.txt                Pip requirements, grouped by pipeline stage
check_environment.py            Verifies the environment is ready to run
configs/pipeline.example.yaml   Unified config (all 3 stages + evaluation)
configs/equivalence_only.example.yaml  Traditional exhaustive equivalence-only OM config
llms/
  llm_config.py                  Named LLM registry (vLLM / OpenAI)
  llm_factory.py                 Builds + caches a LangChain ChatOpenAI client per llm_key
toolkit/                         Stage 1 building blocks (see walkthrough above)
  build_concept_cards.py
  build_embeddings.py
  build_taxonomy_index.py
  global_retriever.py
agents/                          Stage 2 building blocks (see walkthrough above)
  base_agent.py
  agent_es.py
  agent_ev.py
  agent_sd_iterative.py
  agent_sd_fallback.py
pipeline/
  config.py
  stage1_prepare_candidates.py
  stage2_agent_reasoning.py
  stage3_lexical_conflict.py
  run_pipeline.py
evaluation/
  evaluate.py
tests/
```
