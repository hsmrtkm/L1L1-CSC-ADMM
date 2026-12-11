"""admm_l1l1 の収束判定(eps_abs, eps_rel)のテスト"""

import torch

from src.ops import filters_to_fft, apply_D, apply_Dt, soft_threshold
from src.admm import admm_l1l1, solve_x

# テストは誤差を小さくするため倍精度で行う
torch.set_default_dtype(torch.float64)


def _problem(lowpass=False, H=64, W=48):
    """H×W のランダム画像とランダム辞書(K=8)。lowpass=True なら先頭にインパルスフィルタを足す"""
    g = torch.Generator().manual_seed(0)
    filters = torch.randn(8, 7, 5, generator=g) * 0.1
    wl1, wgr, mu = None, None, 0.0
    if lowpass:
        delta = torch.zeros(1, 7, 5)
        delta[0, 3, 2] = 1.0
        filters = torch.cat([delta, filters])
        wl1 = torch.tensor([0.0] + [1.0] * 8)
        wgr = torch.tensor([1.0] + [0.0] * 8)
        mu = 5.0
    Dhat = filters_to_fft(filters, H, W)
    s = torch.rand(1, 1, H, W, generator=g)
    return dict(s=s, Dhat=Dhat, lam=0.05, rho=1.0, mu=mu, wl1=wl1, wgr=wgr)


def test_no_tolerance_runs_all_iterations():
    """許容誤差を渡さなければ、従来どおり n_iter 回すべて回す"""
    _, _, hist = admm_l1l1(n_iter=37, **_problem())
    assert hist["iter"][-1] == 36
    assert "eps_pri" not in hist


def test_check_does_not_change_iterates():
    """判定をしても(止まらない限り)x は判定なしとまったく同じになる"""
    p = _problem(lowpass=True)
    x_a, Dx_a, _ = admm_l1l1(n_iter=50, **p)
    x_b, Dx_b, hist = admm_l1l1(n_iter=50, eps_abs=0.0, eps_rel=0.0, **p)  # 許容誤差 0 → 止まらない
    assert hist["iter"][-1] == 49
    assert torch.equal(x_a, x_b)
    assert torch.equal(Dx_a, Dx_b)


def test_stops_when_criteria_met():
    """最大回数より前に止まり、止まった時点で主残差・双対残差がどちらも許容誤差以下"""
    n_max = 5000
    _, _, hist = admm_l1l1(n_iter=n_max, eps_abs=1e-6, eps_rel=1e-3, **_problem(lowpass=True))
    n_run = hist["iter"][-1] + 1
    assert n_run < n_max
    r = (hist["r0"][-1] ** 2 + hist["r1"][-1] ** 2) ** 0.5
    assert r <= hist["eps_pri"][-1]
    assert hist["s"][-1] <= hist["eps_dual"][-1]


def test_tighter_tolerance_runs_longer_and_gets_closer():
    """許容誤差を厳しくすると反復回数が増え、目的関数が「十分長く回した値」に近づく

    時間がかかるので小さい画像 (32×24) で行う。
    """
    p = _problem(lowpass=True, H=32, W=24)
    _, _, h_ref = admm_l1l1(n_iter=2000, **p)                               # 「十分長く回した値」
    _, _, h_loose = admm_l1l1(n_iter=2000, eps_abs=1e-6, eps_rel=1e-2, **p)
    _, _, h_tight = admm_l1l1(n_iter=2000, eps_abs=1e-6, eps_rel=1e-4, **p)
    assert h_tight["iter"][-1] > h_loose["iter"][-1]
    assert h_tight["iter"][-1] + 1 < 2000          # 最大回数に達して止まったのではないこと
    ref = h_ref["obj"][-1]
    assert abs(h_tight["obj"][-1] - ref) < abs(h_loose["obj"][-1] - ref)
    assert abs(h_tight["obj"][-1] - ref) < 1e-3 * ref


def test_dual_residual_first_iteration():
    """1 回目の双対残差が定義 ρ‖Dᵀ(z0 − 0) + (z1 − 0)‖ どおりになる(手で 1 反復計算して比べる)"""
    p = _problem()
    s, Dhat, lam, rho = p["s"], p["Dhat"], p["lam"], p["rho"]
    _, _, hist = admm_l1l1(n_iter=1, **p)

    # 初期値はすべて 0 なので、1 回目は b = Dᵀ s
    x = solve_x(apply_Dt(s, Dhat), Dhat)
    Dx = apply_D(x, Dhat)
    z0 = soft_threshold(Dx - s, 1 / rho)
    z1 = soft_threshold(x, lam / rho)
    expected = rho * (apply_Dt(z0, Dhat) + z1).norm().item()
    assert abs(hist["s"][0] - expected) < 1e-10 * max(1.0, expected)
