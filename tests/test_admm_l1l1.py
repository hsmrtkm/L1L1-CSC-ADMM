import torch

from src.ops import filters_to_fft
from src.admm import admm_l1l1

torch.set_default_dtype(torch.float64)


def _run(lam=0.05, rho=1.0, n_iter=200):
    """64×64 のランダム画像とランダム辞書で ADMM を回す"""
    g = torch.Generator().manual_seed(0)
    Dhat = filters_to_fft(torch.randn(8, 7, 7, generator=g) * 0.1, 64, 64)
    s = torch.rand(1, 1, 64, 64, generator=g)
    return admm_l1l1(s, Dhat, lam=lam, rho=rho, n_iter=n_iter)


def test_output_shapes():
    x, Dx, _ = _run(n_iter=5)
    assert x.shape == (1, 8, 64, 64)
    assert Dx.shape == (1, 1, 64, 64)


def test_objective_decreases():
    """目的関数が最初より十分小さくなる"""
    _, _, hist = _run()
    assert hist["obj"][-1] < hist["obj"][0]


def test_primal_residual_converges():
    """主残差(制約のずれ)が最初の 1% 未満まで小さくなる"""
    _, _, hist = _run()
    assert hist["r0"][-1] < 0.01 * hist["r0"][0]
    assert hist["r1"][-1] < 0.01 * hist["r1"][0]


def test_dual_variable_bounds():
    """毎回 ‖u0‖∞ ≤ 1/ρ、‖u1‖∞ ≤ λ/ρ が成り立つ"""
    lam, rho = 0.05, 1.0
    _, _, hist = _run(lam=lam, rho=rho)
    tol = 1e-9
    assert all(v <= 1 / rho + tol for v in hist["u0_max"])
    assert all(v <= lam / rho + tol for v in hist["u1_max"])