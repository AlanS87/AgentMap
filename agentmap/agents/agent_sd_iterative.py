"""
AgentSD — Subsumption Discovery (iterative search step).

Given the source concept and the current candidate set C_i, choose the
nearest broader candidate, or NONE if no candidate is clearly broader
(triggering the caller to expand to parents and try again). This is the
exact prompt reported in the paper's Appendix.
"""

from __future__ import annotations

from typing import List

from agents.base_agent import (
    BaseSelectorAgent,
    Candidate,
    Source,
    Result,
)

__all__ = ["Candidate", "Source", "Result", "run"]


INSTRUCTION = """Given one source concept and a list of candidate concepts.

Task:
Choose the nearest broader candidate for the source.
If none is clearly broader, choose NONE.

Rules:
- A valid choice must be broader than the source.
- It must be the closest available parent-level concept.
- Do not choose candidates that are only related, part-based, sibling-level, or more specific.
- Use only the given labels and synonyms.
- Choose exactly one candidate ID, or NONE.

Return exactly this format:

Reasoning:
<brief reason>

Selected:
<candidate_id or NONE>"""

REPAIR_INSTRUCTION = """The previous answer could not be parsed.

Redo the task from the beginning using the source concept and candidate list.

Select exactly one candidate ID if there is a correct parent of the source.
Select NONE if no candidate is the correct parent of the source.
Do not invent candidate IDs.

Return exactly this format and no extra text:

Reasoning:
<short reasoning>

Selected:
<candidate_id or NONE>
"""


class AgentSDIterative(BaseSelectorAgent):
    INSTRUCTION = INSTRUCTION
    REPAIR_INSTRUCTION = REPAIR_INSTRUCTION
    ALLOW_NONE = True
    DECISION_FOUND = "DIRECT_SUBSUMPTION"
    DECISION_NOT_FOUND = "NOT_FOUND"


def run(
    source: Source,
    candidates: List[Candidate],
    llm_key: str = "qwen_7b_vllm",
    max_retries: int = 1,
) -> Result:
    return AgentSDIterative.run(source, candidates, llm_key=llm_key, max_retries=max_retries)
