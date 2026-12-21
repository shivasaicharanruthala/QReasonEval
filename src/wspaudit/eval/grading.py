"""Answer extraction and grading for math benchmarks (GSM8K, MATH-500).

If the `math-verify` package is installed (it is on the GPU pod via setup_gpu.sh), symbolic
equivalence is used for MATH answers; otherwise a normalized string/number comparison is used.
"""
from __future__ import annotations

import re

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


# ---------- GSM8K ----------

def gsm8k_gold(answer_field: str) -> str:
    """GSM8K gold answers end with '#### <number>'."""
    return normalize_number(answer_field.split("####")[-1])


def normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return s
    if x != x or x in (float("inf"), float("-inf")):   # "nan", "inf", 1e999: keep the text
        return s
    return str(int(x)) if x == int(x) else str(x)


# ---------- thinking / answer splitting ----------

def split_thinking(text: str, think_end: str = "</think>") -> tuple[str, str, bool]:
    """Return (thinking, final_answer, finished_thinking)."""
    if think_end in text:
        thinking, final = text.split(think_end, 1)
        return thinking, final, True
    return text, "", False


def all_boxed(text: str) -> list[str]:
    """Contents of every \\boxed{...} (or \\fbox{...}), with nested braces handled."""
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        i, depth = m.end(), 1
        start = i
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            out.append(text[start:i - 1].strip())
    return out


def last_boxed(text: str) -> str | None:
    b = all_boxed(text)
    return b[-1] if b else None


def extract_answer(final_text: str) -> str | None:
    """Prefer the last \\boxed{...}; fall back to the last number."""
    b = last_boxed(final_text)
    if b is not None:
        return b
    nums = re.findall(_NUM, final_text)
    return normalize_number(nums[-1]) if nums else None


# ---------- MATH answer normalization ----------

def strip_latex(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^{}]*)\}", r"\1", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""),
                 ("dfrac", "frac"), ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\%", ""), ("%", ""), ("\\$", ""), ("$", "")]:
        s = s.replace(a, b)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)        # \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)                     # "x = 5" -> "5"
    s = s.replace(" ", "").rstrip(".")
    if re.fullmatch(_NUM, s):
        s = normalize_number(s)
    return s


def _math_verify_equal(pred: str, gold: str) -> bool | None:
    try:
        from math_verify import parse, verify
    except ImportError:
        return None
    try:
        g = parse(f"${gold}$")
        p = parse(f"${pred}$")
        if not g or not p:
            return None
        return bool(verify(g, p))
    except Exception:  # noqa: BLE001
        return None


def is_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    if strip_latex(pred) == strip_latex(gold):
        return True
    mv = _math_verify_equal(pred, gold)
    return bool(mv)
