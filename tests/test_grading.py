from wspaudit.eval.grading import (all_boxed, extract_answer, gsm8k_gold, is_correct, last_boxed,
                                   split_thinking, strip_latex)


def test_gold():
    assert gsm8k_gold("Some steps\n#### 1,234") == "1234"


def test_boxed_preferred():
    assert extract_answer("so 3 apples... \\boxed{42}. Also 7.") == "42"


def test_last_number_fallback():
    assert extract_answer("The answer is 18.") == "18"


def test_float_normalization():
    assert is_correct("18.0", "18")


def test_unfinished_thinking_has_no_answer():
    thinking, final, done = split_thinking("loop loop loop", "</think>")
    assert not done and final == ""
    assert extract_answer(final) is None


def test_split():
    t, f, done = split_thinking("abc</think>\\boxed{5}")
    assert done and t == "abc" and extract_answer(f) == "5"


def test_nested_boxed():
    assert last_boxed("x \\boxed{\\frac{1}{2}} y") == "\\frac{1}{2}"
    assert all_boxed("\\boxed{1} and \\boxed{\\sqrt{2}}") == ["1", "\\sqrt{2}"]


def test_latex_normalization():
    assert strip_latex("\\dfrac{1}{2}") == strip_latex("\\frac12")
    assert strip_latex("x = 5") == "5"
    assert strip_latex("\\text{(B)}") == "(B)"
    assert strip_latex("90^\\circ") == "90"
    assert is_correct("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})")


def test_wrong_answer():
    assert not is_correct("7", "8")
    assert not is_correct(None, "8")


def test_normalize_number_non_finite():
    from wspaudit.eval.grading import normalize_number
    assert normalize_number("inf") == "inf"
    assert normalize_number("1e999") == "1e999"
    assert normalize_number("nan") == "nan"


def test_mcnemar_exact():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("analyze", pathlib.Path(__file__).parents[1] / "scripts/analyze.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.mcnemar_exact(0, 0) == 1.0
    assert abs(m.mcnemar_exact(10, 10) - 1.0) < 1e-9
    assert m.mcnemar_exact(0, 10) < 0.002
