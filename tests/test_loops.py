from wspaudit.eval.penalties import build_logit_bias, marker_token_ids
from wspaudit.loops.metrics import (intermediate_answers, is_looping, marker_rate, overthinking_error,
                                    tail_compression_ratio)


def test_repetitive_tail_detected_as_loop():
    text = "Let me start. " + "Wait, let me recompute 3 + 4 = 7 again.\n" * 300
    assert tail_compression_ratio(text) < 0.2
    assert is_looping(text, hit_cap=True)
    assert not is_looping(text, hit_cap=False)   # only capped traces count as loops


def test_normal_text_not_loop():
    import random
    random.seed(0)
    words = ["alpha", "beta", "gamma", "delta", "sum", "prime", "factor", "triangle", "angle", "root"]
    text = " ".join(random.choice(words) + str(random.randint(0, 999)) for _ in range(2000))
    assert not is_looping(text, hit_cap=True)


def test_marker_rate():
    assert marker_rate("Wait, but maybe not. Alternatively try x.") > 0
    assert marker_rate("Compute the sum of the series.") == 0


def test_overthinking_error():
    thinking = "So the total is \\boxed{255}. Wait, maybe it means base 10? Then 11111111."
    assert "255" in intermediate_answers(thinking)
    assert overthinking_error(thinking, final_correct=False, gold="255")
    assert not overthinking_error(thinking, final_correct=True, gold="255")
    assert not overthinking_error("no answer here", final_correct=False, gold="255")


class FakeTok:
    vocab = {}

    def encode(self, s, add_special_tokens=False):
        return [self.vocab.setdefault(s.strip(), len(self.vocab))]


def test_logit_bias():
    tok = FakeTok()
    assert build_logit_bias(tok, 0) == {}
    bias = build_logit_bias(tok, 5.0)
    assert bias and all(v == -5.0 for v in bias.values())
    assert len(marker_token_ids(tok)) == len(bias)
