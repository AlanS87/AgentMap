"""
AgentSD — Subsumption Discovery (fallback / final selection step).

Called once, after d_max upward expansions, over the complete search
trajectory C0 ∪ C1 ∪ ... ∪ C_dmax, when the iterative step
(`agent_sd_iterative.py`) never found a valid subsumer. Unlike the
iterative step, NONE is not an option here — the agent must commit to
the best available broader candidate. This is the exact prompt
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
Select the candidate that is the closest broader concept of the source concept.

Definitions:
- A broader concept is a parent-level or ancestor-level concept that can subsume the source.
- The selected candidate should be semantically broader than the source, not equivalent to it, not narrower than it, and not merely related to it.
- If multiple candidates are broader, select the most specific and closest broader candidate.
- You must select exactly one candidate from the list.

Reasoning procedure:
1. Identify whether each plausible candidate is broader than the source.
2. Exclude candidates that are equivalent, narrower, sibling concepts, parts, attributes, or merely related concepts.
3. Among the remaining broader candidates, choose the closest and most specific one.
4. If no candidate is a perfect direct parent, choose the best available broader candidate.

Output format:
Return exactly this format:

Reasoning:
<brief reason>

Selected:
<candidate_id>
"""

REPAIR_INSTRUCTION = """The previous answer could not be parsed.

Redo the task from the beginning using the source concept and candidate list.

Task:
Select exactly one candidate that is the closest broader concept of the source concept.

Rules:
- Select one candidate ID from the given list.
- Do not select NONE.
- Do not invent candidate IDs.
- If no candidate is a perfect direct parent, choose the best available broader candidate.

Return exactly this format and no extra text:

Reasoning:
<short reasoning>

Selected:
<candidate_id>
"""


class AgentSDFallback(BaseSelectorAgent):
    INSTRUCTION = INSTRUCTION
    REPAIR_INSTRUCTION = REPAIR_INSTRUCTION
    ALLOW_NONE = False
    DECISION_FOUND = "DIRECT_SUBSUMPTION"
    DECISION_NOT_FOUND = ""


def run(
    source: Source,
    candidates: List[Candidate],
    llm_key: str = "qwen_7b_vllm",
    max_retries: int = 1,
) -> Result:
    return AgentSDFallback.run(source, candidates, llm_key=llm_key, max_retries=max_retries)
