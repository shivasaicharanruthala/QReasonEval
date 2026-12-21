"""Benchmark loading. Each item: {"id", "question", "gold", "meta"}.

Problem order is fixed (no shuffling) so every method sees the same problems.
"""
from __future__ import annotations

from .grading import gsm8k_gold, last_boxed

# Dataset ids are configurable here; check they still exist on the Hub before a full run.
DATASETS = {
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "math500": ("HuggingFaceH4/MATH-500", None, "test"),
    # Fitting split for edits: MATH *training* problems (disjoint from MATH-500, which is from MATH test).
    "math_train": ("DigitalLearningGmbH/MATH-lighteval", "default", "train"),
    # AIME 2024 + 2025 (60 problems, integer answers); loaded from two sources below.
    "aime": (None, None, None),
}
AIME_SOURCES = [("HuggingFaceH4/aime_2024", "train", 2024), ("MathArena/aime_2025", "train", 2025)]


def load_problems(name: str, split: str | None = None, max_problems: int | None = None, offset: int = 0):
    from datasets import load_dataset

    if name == "aime":
        items = []
        for repo, split, year in AIME_SOURCES:
            for i, r in enumerate(load_dataset(repo, split=split)):
                items.append({"id": f"aime{year}-{i}", "question": r["problem"], "gold": str(r["answer"]).strip(),
                              "meta": {"year": year, "level": f"aime{year}"}})
        items = items[offset:]
        return items[:max_problems] if max_problems else items

    repo, cfg, default_split = DATASETS[name]
    ds = load_dataset(repo, cfg, split=split or default_split) if cfg else load_dataset(repo, split=split or default_split)

    items = []
    for i, r in enumerate(ds):
        if name == "gsm8k":
            items.append({"id": f"gsm8k-{i}", "question": r["question"], "gold": gsm8k_gold(r["answer"]), "meta": {}})
        elif name == "math500":
            items.append({"id": r.get("unique_id", f"math500-{i}"), "question": r["problem"], "gold": r["answer"],
                          "meta": {"level": r.get("level"), "subject": r.get("subject")}})
        elif name == "math_train":
            gold = last_boxed(r["solution"])
            if gold is None:
                continue
            items.append({"id": f"mathtrain-{i}", "question": r["problem"], "gold": gold,
                          "meta": {"level": r.get("level"), "subject": r.get("type")}})
    items = items[offset:]
    return items[:max_problems] if max_problems else items
