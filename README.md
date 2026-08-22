# AgentMap — Code and Benchmark Construction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![AgentMap pipeline overview](assets/pipeline_overview.png)

This repository has two independent parts, matching the paper's two
contributions:

```
benchmark/   How the Hybrid Ontology Matching (HOM) benchmark is built
             from raw OM task data — see benchmark/README.md
agentmap/    The AgentMap framework itself (candidate retrieval, the
             AgentES/AgentEV/AgentSD multi-agent reasoning pipeline, lexical
             matching + conflict resolution, evaluation)
             — see agentmap/README.md
```

`benchmark/` produces two files that `agentmap/` then reads as input:
a pruned target ontology and a `SrcEntity`/`TgtEntity`/`relation` test
table (`T_test = T_eq ∪ T_sub`). Everything downstream of that hand-off
— candidate retrieval, the three agents, lexical matching, evaluation
— lives entirely in `agentmap/` and never touches the benchmark
construction code.

```
benchmark/  →  pruned ontology + T_test table  →  agentmap/
```

Each subdirectory is self-contained with its own `README.md`,
`requirements.txt`, `check_environment.py`, and `tests/` — start with
whichever one you're interested in; there's no need to read both to
understand either.

## Citation

If you use this code or the AgentMap framework, please cite the paper:

```bibtex
@article{song2026agentmap,
  title={AgentMap: Joint Equivalence and Subsumption Discovery for Ontology Matching},
  author={Song, Yiping and Chen, Jiaoyan and Schmidt, Renate and Yang, Hui and Zhang, Wen},
  journal={arXiv preprint arXiv:2607.27130},
  year={2026}
}
```

(Also encoded in `CITATION.cff`, so GitHub shows a "Cite this
repository" button on the repo page.)

## License

Released under the [MIT License](LICENSE).
