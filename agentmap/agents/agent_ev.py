"""
AgentEV — Equivalence Verification (granularity refinement).

Given the source concept and the small refined candidate set
Cref = {c_hat_t, p*, ch*} (AgentES's pick plus its most similar
parent/child), pick the single best candidate as the final
equivalence result. This is the exact prompt reported in the
paper's Appendix.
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


INSTRUCTION = """Given one source concept and a small list of candidate concepts.

Task:
Select the single best candidate as the final equivalence result.

The correct result should:
have the same core meaning as the source
match the source granularity best


Rules:
Always select exactly one candidate ID from the given list.
Do not invent candidate IDs.

Return exactly this format and no extra text:

Reasoning:
<short reasoning>

Selected:
<candidate_id>
"""

REPAIR_INSTRUCTION = """The previous answer could not be parsed.

Redo the task from the beginning using the source concept and candidate list.

Select the single best candidate as the final equivalence result.
Select exactly one candidate ID from the candidate list.
Do not invent candidate IDs.

Return exactly this format and no extra text:

Reasoning:
<short reasoning>

Selected:
<candidate_id>
"""


class AgentEV(BaseSelectorAgent):
    INSTRUCTION = INSTRUCTION
    REPAIR_INSTRUCTION = REPAIR_INSTRUCTION
    ALLOW_NONE = False
    DECISION_FOUND = ""  # matches original: this agent never reports a `decision`
    DECISION_NOT_FOUND = ""


def run(
    source: Source,
    candidates: List[Candidate],
    llm_key: str = "qwen_7b_vllm",
    max_retries: int = 1,
) -> Result:
    return AgentEV.run(source, candidates, llm_key=llm_key, max_retries=max_retries)
