"""Trace-level metrics for overthinking and loops.

These are deliberately simple, documented heuristics. Report them alongside raw counts and
spot-check by reading traces; tune thresholds on the fitting split, never on the test set.
"""
from __future__ import annotations

import re
import zlib

from ..eval.grading import all_boxed, is_correct

# Words that open a new reasoning branch, used only for the marker_rate metric. The logit penalty
# uses Meta's exact 50-token list (eval/penalties.py, META_MARKERS).
OVERTHINKING_MARKERS = ["wait", "but", "alternatively", "hmm", "however", "actually", "maybe",
                        "perhaps", "hold on", "let me check", "double-check", "re-examine"]


def tail_compression_ratio(text: str, tail_chars: int = 6000) -> float:
    """zlib-compressed size / raw size of the last `tail_chars` characters. Low = repetitive."""
    tail = text[-tail_chars:].encode()
    if len(tail) < 200:
        return 1.0
    return len(zlib.compress(tail, 9)) / len(tail)


def repeated_line_fraction(text: str, tail_lines: int = 200) -> float:
    lines = [ln.strip() for ln in text.splitlines()[-tail_lines:] if len(ln.strip()) > 20]
    if len(lines) < 10:
        return 0.0
    return 1 - len(set(lines)) / len(lines)


def is_looping(text: str, hit_cap: bool, ratio_threshold: float = 0.20, line_threshold: float = 0.5) -> bool:
    """A capped trace whose tail is highly repetitive. Semantic loops (same step, new words) can
    escape this; that's why hit_cap and finished-thinking rates are reported separately."""
    if not hit_cap:
        return False
    return tail_compression_ratio(text) < ratio_threshold or repeated_line_fraction(text) > line_threshold


def marker_rate(text: str) -> float:
    """Overthinking markers per 1,000 words."""
    words = re.findall(r"[A-Za-z'-]+", text.lower())
    if not words:
        return 0.0
    joined = " ".join(words)
    n = sum(len(re.findall(rf"\b{re.escape(m)}\b", joined)) for m in OVERTHINKING_MARKERS)
    return 1000 * n / len(words)


def intermediate_answers(thinking: str) -> list[str]:
    """Candidate answers stated inside the thinking: boxed values and 'the answer is X'."""
    cands = all_boxed(thinking)
    cands += [m.strip(" .$") for m in re.findall(r"answer is\s*:?\s*\$?([^\n$]{1,40})", thinking, flags=re.I)]
    return cands


def overthinking_error(thinking: str, final_correct: bool, gold: str) -> bool:
    """Meta's definition: the final answer is wrong (or missing) although a correct answer
    appeared at an intermediate step of the thinking."""
    if final_correct:
        return False
    return any(is_correct(c, gold) for c in intermediate_answers(thinking))
