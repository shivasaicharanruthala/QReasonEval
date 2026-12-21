import pytest

torch = pytest.importorskip("torch")

from wspaudit.edits.lora import lora_factors, parse_layers


def test_rank1_lora_equals_projection():
    torch.manual_seed(0)
    W = torch.randn(64, 96)
    u = torch.randn(64)
    for alpha in (0.5, 1.0):
        A, B = lora_factors(W, u, alpha)
        un = u / u.norm()
        P = torch.eye(64) - alpha * torch.outer(un, un)
        assert torch.allclose(W + B @ A, P @ W, atol=1e-5)


def test_full_projection_removes_component():
    torch.manual_seed(1)
    W = torch.randn(32, 40)
    u = torch.randn(32)
    A, B = lora_factors(W, u, 1.0)
    out = (W + B @ A) @ torch.randn(40)
    assert abs(float(out @ (u / u.norm()))) < 1e-4


def test_parse_layers():
    assert parse_layers("all", 4) == [0, 1, 2, 3]
    assert parse_layers("2-4,7", 28) == [2, 3, 4, 7]
