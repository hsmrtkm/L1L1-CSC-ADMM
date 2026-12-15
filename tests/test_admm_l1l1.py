import torch

from src.ops import filters_to_fft
from src.admm import admm_l1l1

torch.set_default_dtype(torch.float64)


def _run(lam=0.05, rho=1.0, n_iter=200):
    """64x64 のランダム画像とランダム辞書で ADMM を回す"""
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


def test_impulse_lowpass_map():
    """インパルスフィルタ + 勾配ペナルティ版でも、主残差が収束し双対変数が上限内に収まる"""
    lam, rho, mu = 0.05, 1.0, 5.0
    g = torch.Generator().manual_seed(0)
    filters = torch.randn(8, 7, 7, generator=g) * 0.1
    delta = torch.zeros(1, 7, 7)
    delta[0, 3, 3] = 1.0
    Dhat = filters_to_fft(torch.cat([delta, filters]), 64, 64)
    s = torch.rand(1, 1, 64, 64, generator=g)
    wl1 = torch.tensor([0.0] + [1.0] * 8)
    wgr = torch.tensor([1.0] + [0.0] * 8)
    _, _, hist = admm_l1l1(s, Dhat, lam=lam, rho=rho, n_iter=200, mu=mu, wl1=wl1, wgr=wgr)
    assert hist["obj"][-1] < hist["obj"][0]
    assert hist["r0"][-1] < 0.01 * hist["r0"][0]
    assert all(v <= 1 / rho + 1e-9 for v in hist["u0_max"])
    assert all(v <= lam / rho + 1e-9 for v in hist["u1_max"])

def test_rejects_zero_iterations():
    """n_iter < 1 はエラーにする(記録が空になり、呼び出し側で IndexError になるため。コードレビューの指摘)"""
    import pytest
    with pytest.raises(ValueError, match="n_iter"):
        _run(n_iter=0)
