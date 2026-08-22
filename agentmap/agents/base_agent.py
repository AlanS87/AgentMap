"""
Shared building blocks for the four selector agents (AgentES / AgentEV /
AgentSD-iterative / AgentSD-fallback).

The four agents in the original codebase were four nearly-identical
copies of the same Candidate/Source/Result dataclasses, the same
"Reasoning:/Selected:" regex parser, and the same retry-once-on-parse-
failure `run()` loop. Only three things actually differ between them:

    1. the system prompt (INSTRUCTION / REPAIR_INSTRUCTION)
    2. whether "NONE" is an acceptable answer (ALLOW_NONE)
    3. what `decision` string to report for a NONE vs a real selection

This module factors out everything except those three things.
Each `agents/agent_*.py` file just subclasses `BaseSelectorAgent`
and exposes a thin `Source` / `Candidate` / `run()` API so existing
call sites (`from agents.agent_es import Source, Candidate, run`)
keep working unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Set

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llms.llm_factory import make_llm

REASONING_RE = re.compile(
    r"Reasoning\s*:\s*(.*?)(?:\n\s*Selected\s*:|$)",
    re.IGNORECASE | re.DOTALL,
)
SELECTED_RE = re.compile(
    r"Selected\s*:\s*([^\n\r]+)",
    re.IGNORECASE,
)


@dataclass
class Candidate:
    candidate_id: str
    label: str
    synonyms: Optional[List[str]] = field(default_factory=list)
    definition: str = ""

    def to_text(self) -> str:
        lines = [f"ID: {self.candidate_id}", f"Label: {self.label}"]
        if self.synonyms:
            lines.append(f"Synonyms: {'; '.join(self.synonyms)}")
        if self.definition and self.definition.strip():
            lines.append(f"Definition: {self.definition.strip()}")
        return "\n".join(lines) + "\n"


@dataclass
class Source:
    label: str
    synonyms: Optional[List[str]] = field(default_factory=list)
    definition: str = ""

    def to_text(self) -> str:
        lines = [f"Label: {self.label}"]
        if self.synonyms:
            lines.append(f"Synonyms: {'; '.join(self.synonyms)}")
        if self.definition and self.definition.strip():
            lines.append(f"Definition: {self.definition.strip()}")
        return "\n".join(lines) + "\n"


@dataclass
class Result:
    thought: str
    selected: str
    raw: str
    decision: str = ""
    parse_status: str = "ok"


def _normalise_selected(
    raw_selected: str,
    valid_ids: Set[str],
    allow_none: bool,
) -> str:
    """
    Mirrors the original per-agent `normalise_selected` exactly:
    - empty text -> "NONE" if NONE is a legal answer, else unparseable ("")
    - explicit "NONE" keyword -> "NONE" if legal, else unparseable ("")
    - a known candidate id (exact or as a whole-word substring) -> that id
    - anything else (garbled, no match) -> "" (unparseable -> triggers a
      repair retry in `run()`), regardless of `allow_none`. Returning
      "NONE" here for genuinely garbled output would silently swallow
      parse failures instead of retrying.
    """
    text = raw_selected.strip()

    if not text:
        return "NONE" if allow_none else ""

    if re.search(r"\bNONE\b", text, re.IGNORECASE):
        return "NONE" if allow_none else ""

    if text in valid_ids:
        return text

    for cid in valid_ids:
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(cid)}(?![A-Za-z0-9_])"
        if re.search(pattern, text):
            return cid

    return ""


class BaseSelectorAgent:
    """
    Subclass and set:
        INSTRUCTION: str
        REPAIR_INSTRUCTION: str
        ALLOW_NONE: bool
        DECISION_FOUND: str        -- decision label when a real candidate is chosen
        DECISION_NOT_FOUND: str    -- decision label when NONE is chosen (only used if ALLOW_NONE)
    """

    INSTRUCTION: str = ""
    REPAIR_INSTRUCTION: str = ""
    ALLOW_NONE: bool = False
    DECISION_FOUND: str = ""
    DECISION_NOT_FOUND: str = ""

    @classmethod
    def build_input(cls, source: Source, candidates: List[Candidate]) -> dict:
        if not candidates:
            raise ValueError("Candidates list must not be empty.")
        candidate_text = "\n\n".join(c.to_text() for c in candidates)
        return {
            "instruction": cls.INSTRUCTION,
            "input": f"Source:\n{source.to_text()}\n\nCandidates:\n{candidate_text}",
        }

    @classmethod
    def build_repair_input(
        cls, source: Source, candidates: List[Candidate], bad_output: str
    ) -> dict:
        candidate_text = "\n\n".join(c.to_text() for c in candidates)
        return {
            "instruction": cls.REPAIR_INSTRUCTION,
            "input": (
                f"Source:\n{source.to_text()}\n\n"
                f"Candidates:\n{candidate_text}\n\n"
                f"Previous unparseable answer:\n{bad_output}"
            ),
        }

    @staticmethod
    def make_chain(llm_key: str):
        llm = make_llm(llm_key)
        prompt = ChatPromptTemplate.from_messages(
            [("system", "{instruction}"), ("human", "{input}")]
        )
        return prompt | llm | StrOutputParser()

    @classmethod
    def parse_output(cls, text: str, candidates: List[Candidate]) -> Result:
        valid_ids = {c.candidate_id for c in candidates}

        reasoning_match = REASONING_RE.search(text)
        selected_match = SELECTED_RE.search(text)

        thought = reasoning_match.group(1).strip() if reasoning_match else ""

        selected = ""
        if selected_match:
            selected = _normalise_selected(selected_match.group(1), valid_ids, cls.ALLOW_NONE)
        if not selected:
            selected = _normalise_selected(text, valid_ids, cls.ALLOW_NONE)

        if not selected:
            raise ValueError(f"Parse failed:\n{text}")

        if cls.ALLOW_NONE:
            decision = cls.DECISION_NOT_FOUND if selected == "NONE" else cls.DECISION_FOUND
        else:
            decision = cls.DECISION_FOUND

        return Result(
            thought=thought,
            selected=selected,
            raw=text,
            decision=decision,
            parse_status="ok",
        )

    @classmethod
    def run(
        cls,
        source: Source,
        candidates: List[Candidate],
        llm_key: str,
        max_retries: int = 1,
    ) -> Result:
        chain = cls.make_chain(llm_key)

        payload = cls.build_input(source, candidates)
        output = chain.invoke(payload)

        try:
            return cls.parse_output(output, candidates)
        except ValueError:
            last_output = output

        for _ in range(max_retries):
            repair_payload = cls.build_repair_input(source, candidates, last_output)
            repaired_output = chain.invoke(repair_payload)
            try:
                result = cls.parse_output(repaired_output, candidates)
                result.parse_status = "repaired"
                return result
            except ValueError:
                last_output = repaired_output

        raise ValueError(f"Parse failed after retry:\n{last_output}")
