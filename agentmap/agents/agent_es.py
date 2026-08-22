"""
AgentES — Equivalence Screening.

Given the source concept and the initial candidate set C0, decide whether
any candidate is a valid equivalent concept. This is the exact prompt
reported in the paper's Appendix.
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
Determine whether any candidate is the correct equivalent concept of the source.

Equivalent means:
- refers to the same real-world entity or concept
- same meaning
- same level of specificity


If no exact equivalent exists, select NONE.

Rules:
- Select exactly one candidate ID, or NONE.
- Do not invent candidate IDs.

Return exactly this format:

Reasoning:
<short reasoning>

Selected:
<candidate_id or NONE>
"""

REPAIR_INSTRUCTION = """The previous answer could not be parsed.

Redo the task from the beginning using the source concept and candidate list.

Select exactly one candidate ID if there is a correct equivalent concept.
Select NONE if no candidate is the correct equivalent concept.

Return exactly this format and no extra text:

Reasoning:
<short reasoning>

Selected:
<candidate_id or NONE>
"""


class AgentES(BaseSelectorAgent):
    INSTRUCTION = INSTRUCTION
    REPAIR_INSTRUCTION = REPAIR_INSTRUCTION
    ALLOW_NONE = True
    DECISION_FOUND = "EQUIVALENCE_FOUND"
    DECISION_NOT_FOUND = "NOT_FOUND"


def run(
    source: Source,
    candidates: List[Candidate],
    llm_key: str = "qwen_7b_vllm",
    max_retries: int = 1,
) -> Result:
    return AgentES.run(source, candidates, llm_key=llm_key, max_retries=max_retries)
