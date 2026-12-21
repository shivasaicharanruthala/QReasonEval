"""Decoding-time baselines: a fixed logit penalty on overthinking markers (Meta, arXiv 2606.00206).

Meta penalizes exactly 50 token ids: each marker word WITH a leading space (their Appendix C,
Table 8, tokens written "_perhaps", "_Wait", ...). Space-free variants are distinct ids and are
NOT penalized. `build_logit_bias` reproduces that by default (markers="meta").

markers="starter" keeps the older broad heuristic (first token of several spellings of the
starter list in loops.metrics), kept only for comparison.
"""
from __future__ import annotations

from ..loops.metrics import OVERTHINKING_MARKERS

# Meta, arXiv 2606.00206v1, Appendix C, Table 8. Every entry is " " + word.
META_MARKERS = [
    "perhaps", "maybe", "wait", "Wait", "actually", "hold", "Hmm", "hmm", "Alternatively",
    "alternatively", "However", "however", "instead", "Instead", "But", "but", "though",
    "although", "yet", "rather", "unless", "otherwise", "nonetheless", "nevertheless",
    "regardless", "still", "anyway", "Or", "or", "either", "whether", "uncertain", "unsure",
    "possibly", "might", "could", "another", "different", "reconsider", "rethink", "backtrack",
    "retry", "recheck", "revisit", "doubt", "confused", "wrong", "mistake", "error", "incorrect",
]
assert len(META_MARKERS) == 50 and len(set(META_MARKERS)) == 50


def meta_marker_token_ids(tokenizer, markers=META_MARKERS) -> tuple[list[int], list[str]]:
    """Ids of " "+word for each marker that is a single token; also returns the words that are not
    (Meta's list was built on the Qwen-2.5 tokenizer, where all 50 should be single tokens)."""
    ids, multi = [], []
    for w in markers:
        toks = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(toks) == 1:
            ids.append(toks[0])
        else:
            multi.append(w)
    return sorted(set(ids)), multi


def starter_marker_token_ids(tokenizer, markers=OVERTHINKING_MARKERS) -> list[int]:
    ids = set()
    for m in markers:
        for variant in {m, m.capitalize(), " " + m, " " + m.capitalize(), "\n" + m.capitalize()}:
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if variant.startswith("\n") and len(toks) > 1:
                toks = toks[1:]          # drop the newline token, keep the word's first token
            if toks:
                ids.add(toks[0])
    return sorted(ids)


def marker_token_ids(tokenizer, markers: str = "meta") -> list[int]:
    if markers == "meta":
        ids, multi = meta_marker_token_ids(tokenizer)
        if multi:
            print(f"[penalties] warning: not single tokens, skipped: {multi}")
        return ids
    if markers == "starter":
        return starter_marker_token_ids(tokenizer)
    raise ValueError(f"markers must be 'meta' or 'starter', got {markers!r}")


def build_logit_bias(tokenizer, penalty: float, markers: str = "meta") -> dict[int, float]:
    """{token_id: -penalty}. penalty=0 returns {} (no bias)."""
    if penalty <= 0:
        return {}
    return {t: -float(penalty) for t in marker_token_ids(tokenizer, markers)}
