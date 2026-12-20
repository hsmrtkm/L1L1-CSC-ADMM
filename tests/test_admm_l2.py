"""admm_l2(L2 データ項 + 重み付き L1 + 勾配ペナルティ)のテスト"""

import torch

from src.admm import admm_l2
from src.ops import apply_D, apply_Dt, filters_to_fft, grad_fft_sq, soft_threshold

torch.set_default_dtype(torch.float64)


def _problem():
    """小さな問題:[インパルス(低周波用), インパルス(ノイズ用), ランダム辞書 4 本]、インパルスノイズ入りの画像"""
    g = torch.Generator().manual_seed(0)
    H = W = 16
    delta = torch.zeros(1, 5, 5)
    delta[0, 2, 2] = 1.0
    filters = torch.cat([delta, delta, torch.randn(4, 5, 5, generator=g) * 0.2])
    s = 0.3 + 0.4 * torch.rand(1, 1, H, W, generator=g)
    r = torch.rand(1, 1, H, W, generator=g)
    s[r < 0.2] = 0.0
    s[r < 0.1] = 1.0
    wl1 = torch.tensor([0.0, 0.5, 1.0, 1.0, 1.0, 1.0])
    wgr = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return filters_to_fft(filters, H, W), s, wl1, wgr


def _objective(x, s, Dhat, lam, mu, wl1, wgr):
    """½‖Dx − s‖² + λ Σ w_m ‖x_m‖₁ + (μ/2) Σ w_gr,m ‖∇x_m‖²(勾配の項は周波数領域で計算)"""
    H, W = s.shape[-2:]
    g2 = grad_fft_sq(H, W)
    grad = (wgr[None, :, None, None] * g2 * torch.fft.fft2(x).abs() ** 2).sum() / (H * W)
    return (0.5 * ((apply_D(x, Dhat) - s) ** 2).sum()
            + lam * (wl1[None, :, None, None] * x.abs()).sum() + 0.5 * mu * grad).item()


def _fista(s, Dhat, lam, mu, wl1, wgr, n_iter=5000):
    """同じ問題を別の方法(FISTA = 加速付きの近接勾配法)で解く(答え合わせ用)"""
    H, W = s.shape[-2:]
    g2 = grad_fft_sq(H, W)
    L = (Dhat.abs() ** 2).sum(0).max() + mu * wgr.max() * g2.max()          # 滑らかな部分の勾配のリプシッツ定数
    thr = (lam / L) * wl1[None, :, None, None]
    x = y = torch.zeros(1, Dhat.shape[0], H, W)
    t = 1.0
    for _ in range(n_iter):
        grad = apply_Dt(apply_D(y, Dhat) - s, Dhat) \
            + mu * wgr[None, :, None, None] * torch.fft.ifft2(g2 * torch.fft.fft2(y)).real
        x_new = soft_threshold(y - grad / L, thr)
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
        y = x_new + ((t - 1) / t_new) * (x_new - x)
        x, t = x_new, t_new
    return x


def test_output_shapes():
    Dhat, s, wl1, wgr = _problem()
    x, Dx = admm_l2(s, Dhat, lam=0.1, rho=1.0, n_iter=3, mu=1.0, wl1=wl1, wgr=wgr)
    assert x.shape == (1, 6, 16, 16)
    assert Dx.shape == (1, 1, 16, 16)


def test_matches_fista():
    """十分に回すと、FISTA で解いた答えと目的関数の値が一致する(= 正しい問題を解いている)"""
    Dhat, s, wl1, wgr = _problem()
    lam, mu = 0.05, 2.0
    x, Dx = admm_l2(s, Dhat, lam=lam, rho=1.0, n_iter=3000, mu=mu, wl1=wl1, wgr=wgr)
    f_admm = _objective(x, s, Dhat, lam, mu, wl1, wgr)
    f_fista = _objective(_fista(s, Dhat, lam, mu, wl1, wgr), s, Dhat, lam, mu, wl1, wgr)
    assert abs(f_admm - f_fista) < 1e-6 * f_fista
    assert torch.allclose(Dx, apply_D(x, Dhat))


def test_noise_map_absorbs_impulses():
    """ノイズ用マップの重みが小さいと、ノイズ用マップがインパルスノイズを吸い取り、復元画像 Dx − x_1 は s より滑らかになる"""
    Dhat, s, wl1, wgr = _problem()
    wl1[1] = 0.2
    x, Dx = admm_l2(s, Dhat, lam=0.1, rho=1.0, n_iter=500, mu=1.0, wl1=wl1, wgr=wgr)
    out = Dx - x[:, 1:2]
    tv = lambda v: (v[..., 1:, :] - v[..., :-1, :]).abs().sum() + (v[..., :, 1:] - v[..., :, :-1]).abs().sum()
    assert x[:, 1].abs().max() > 0.1
    assert tv(out) < 0.5 * tv(s)


def test_rejects_zero_iterations():
    Dhat, s, wl1, wgr = _problem()
    try:
        admm_l2(s, Dhat, lam=0.1, rho=1.0, n_iter=0)
    except ValueError:
        return
    raise AssertionError("n_iter = 0 で ValueError にならない")
