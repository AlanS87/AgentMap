# Benchmark Construction

Builds the HOM benchmark described in the paper's "Benchmark
Construction" appendix: starting from an ontology-matching task's raw
equivalence gold-standard mappings and OAEI-provided subsumption
source-concept lists, produces (a) a pruned target ontology and (b) a
unified test table `T_test = T_eq ∪ T_sub`, ready to feed into
`../agentmap/`.

## Why this exists as a separate step from AgentMap

Existing OM benchmarks provide equivalence reference mappings, but not
a matched *subsumption* reference — and a source concept's equivalence
target usually still exists in the ontology, so a subsumption-only
evaluation would be trivially solvable by "cheating" via the still-present
equivalent concept. This module derives a genuine subsumption ground
truth (the deleted target's own asserted parent) and physically prunes
the equivalent concepts out of the ontology, so subsumption test cases
are evaluated against an ontology that doesn't already contain the
answer under another name.

## The five steps

Each corresponds directly to a step in the paper's formal benchmark
construction procedure:

| # | Module | Paper correspondence |
|---|--------|----------------------|
| 1 | `clean_equivalence_reference.py` | `A_eq_ref` — clean the raw equivalence mappings down to strict one-to-one pairs |
| 2 | `identify_subsumption_deletions.py` | For each OAEI-designated subsumption source concept, find its equivalence target(s) that need deleting |
| 3 | `split_overlap.py` | Partition `S_overlap = S_eq ∩ S_sub` into disjoint `S_eq_overlap` / `S_sub_overlap`, so every source concept ends up in exactly one final subset |
| 4 | `prune_ontology.py` | Remove the deleted targets from the ontology; ground-truth subsumption target = `parent(deleted target)` in the *original* ontology |
| 5 | `combine_test_table.py` | `T_test = T_eq ∪ T_sub` — the final table |

Data flows in a straight line through all five (each step's output
feeds the next); `config.py` encodes exactly that chain so a single
YAML file only needs to specify the raw input file locations — every
intermediate path is derived automatically.

**Step 4** is the only step that touches the ontology itself (via
DeepOnto) — everything else is pandas table manipulation. It reuses
the same JVM-import-order fix as `agentmap/toolkit/build_concept_cards.py`
(`Ontology`/`OntologyPruner` are bound lazily by `ensure_jvm()`, never
imported at module load time), since `deeponto.onto` otherwise prompts
interactively for JVM memory the first time it's imported — which
aborts immediately in a non-interactive context.

## Output -> AgentMap input

`run_benchmark_construction.py` writes a `benchmark_manifest.json`
whose two top-level fields are exactly what `agentmap`'s own config
needs:

```json
{
  "reference_table_path": ".../food_eqv_sub_table_all.csv",
  "pruned_ontology_path": ".../food_pruned_ontology.owl"
}
```

Point AgentMap's `project.reference_table_path` and
`stage1_candidates.tgt_owl_path` at these two files.

### Traditional equivalence-only OM tasks don't need Steps 2-4

Everything above is specifically for building the paper's *hybrid*
equivalence+subsumption benchmark, where Steps 2-4 exist purely to
derive a subsumption ground truth and prune the ontology so it isn't
trivially solvable. A traditional equivalence-only OM task doesn't
need any of that — it just needs `clean_equivalence_reference.py`'s
1-to-1 output (Step 1), used directly as AgentMap's reference
alignment, and the *original*, unpruned ontology as
`stage1_candidates.tgt_owl_path`. See `agentmap/README.md`'s
"Traditional equivalence-only OM matching" section for the two config
switches (`project.exhaustive_src`, `stage2_agent_reasoning.enable_subsumption`)
that turn AgentMap into this mode.

## Running

```bash
pip install -r requirements.txt   # or reuse the top-level environment.yml
cp configs/food.example.yaml configs/my_task.yaml   # edit the raw data paths
python -m benchmark.run_benchmark_construction --config configs/my_task.yaml
```

Every step is also directly callable on its own (see each module's
docstring) if you only need to re-run part of the chain.

## Tests

```bash
pytest tests/ -v
```

Covers the pandas-level logic of all five steps with synthetic data —
the 1-to-1 filtering rule, the overlap partition's disjointness
guarantee (including the odd-count tie-breaking rule), the final
table's relation labeling and subsampling, and (via a fake ontology
object, no JVM required) Step 4's parent-aggregation logic — plus the
same JVM-import-order regression test used in `agentmap/`.
