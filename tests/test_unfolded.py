"""深層展開ネットワーク UnfoldedL1L1 のテスト"""

import pytest
import torch
import torch.nn.functional as F

from src.admm import admm_l1l1, solve_x
from src.ops import apply_D, apply_Dt, filters_to_fft, grad_fft_sq, soft_threshold
from src.unfolded import UnfoldedL1L1, project_filters

# テストは誤差を小さくするため倍精度で行う
torch.set_default_dtype(torch.float64)


def _problem(seed=0, B=2, M=8, H=32, W=24, h=7, w=5):
    """ランダムな辞書 (M, h, w) と、インパルスノイズ入りのランダムな画像 s (B, 1, H, W)

    ノイズを入れ、ρ > 1(z0 の閾値 1/ρ < 1)で使うことで、z0 が 0 にならず z0 の経路も確かめられる。
    (ノイズなし・ρ = 1 だと |Dx − s + u0| < 1 で z0 が常に 0 になり、z0 まわりの誤りを見逃す)
    """
    g = torch.Generator().manual_seed(seed)
    filters = torch.randn(M, h, w, generator=g) * 0.1
    s = 0.25 + 0.5 * torch.rand(B, 1, H, W, generator=g)
    r = torch.rand(B, 1, H, W, generator=g)
    s[r < 0.2] = 0.0                                              # 20% をインパルスノイズに
    s[r < 0.1] = 1.0
    return filters, s


def _admm_reference(net, s):
    """同じフィルタ・同じ重みで admm_l1l1 を T 回回した結果(比較用)"""
    lam, mu, rho = (v.item() for v in net.params_of_layer(0))
    Dhat = filters_to_fft(net.all_filters().detach(), *s.shape[-2:])
    x, Dx, _ = admm_l1l1(s, Dhat, lam=lam, rho=rho, n_iter=net.T, mu=mu, wl1=net.wl1, wgr=net.wgr)
    return x, Dx


@pytest.mark.parametrize("per_layer", [True, False])
def test_matches_admm_before_training(per_layer):
    """学習前のネットワーク = 同じ値で T 回回した従来 ADMM(x と Dx が数値的に一致)"""
    filters, s = _problem()
    net = UnfoldedL1L1(filters, T=10, lam=0.1, mu=5.0, rho=4.0, per_layer=per_layer)
    with torch.no_grad():
        x_net, Dx_net = net.unrolled(s)
    x_ref, Dx_ref = _admm_reference(net, s)
    assert torch.allclose(x_net, x_ref, rtol=0, atol=1e-10)
    assert torch.allclose(Dx_net, Dx_ref, rtol=0, atol=1e-10)


def test_initial_values():
    """Softplus を通した値が、ちょうど指定した初期値になる"""
    filters, _ = _problem()
    net = UnfoldedL1L1(filters, T=4, lam=2.5, mu=10.0, rho=10.0)
    for k in range(4):
        lam, mu, rho = net.params_of_layer(k)
        assert abs(lam.item() - 2.5) < 1e-12
        assert abs(mu.item() - 10.0) < 1e-12
        assert abs(rho.item() - 10.0) < 1e-12


def test_layerwise_rho_matches_unscaled_reference():
    """層ごとに λ・μ・ρ が違うとき、スケールなしの双対変数 y (= ρu) で書いた ADMM と一致する

    y で書くと ρ が変わっても直す必要がないので、u のスケール直しが正しいかを別の書き方で確かめられる。
    """
    filters, s = _problem(seed=1)
    T = 6
    net = UnfoldedL1L1(filters, T=T, per_layer=True)
    lams = torch.tensor([0.05, 0.1, 0.2, 0.08, 0.15, 0.1])
    mus = torch.tensor([2.0, 5.0, 3.0, 8.0, 4.0, 6.0])
    rhos = torch.tensor([2.0, 4.0, 8.0, 3.0, 6.0, 5.0])
    with torch.no_grad():
        net.raw_lam.copy_(torch.log(torch.expm1(lams)))            # Softplus の逆関数
        net.raw_mu.copy_(torch.log(torch.expm1(mus)))
        net.raw_rho.copy_(torch.log(torch.expm1(rhos)))
        x_net, Dx_net = net.unrolled(s)

    # --- スケールなしの双対変数 y0, y1 で書いた参照用の ADMM ---
    B, _, H, W = s.shape
    Dhat = filters_to_fft(net.all_filters().detach(), H, W)
    K = Dhat.shape[0]
    g2 = grad_fft_sq(H, W)
    wl1 = net.wl1[None, :, None, None]
    z0 = torch.zeros(B, 1, H, W); y0 = torch.zeros(B, 1, H, W)
    z1 = torch.zeros(B, K, H, W); y1 = torch.zeros(B, K, H, W)
    for k in range(T):
        lam, mu, rho = lams[k], mus[k], rhos[k]
        diag = 1 + (mu / rho) * net.wgr[:, None, None] * g2[None]
        x = solve_x(apply_Dt(z0 + s - y0 / rho, Dhat) + (z1 - y1 / rho), Dhat, diag)
        Dx = apply_D(x, Dhat)
        z0 = soft_threshold(Dx - s + y0 / rho, 1 / rho)
        z1 = soft_threshold(x + y1 / rho, (lam / rho) * wl1)
        y0 = y0 + rho * (Dx - s - z0)
        y1 = y1 + rho * (x - z1)

    assert torch.allclose(x_net, x, rtol=0, atol=1e-10)
    assert torch.allclose(Dx_net, Dx, rtol=0, atol=1e-10)


def test_gradients_flow():
    """逆伝播が通り、フィルタ・μ・ρ と最後以外の層の λ に勾配が来る

    最後の層の λ は、出力 Dx を計算した後の z1 の更新にしか使われないので、勾配は 0 になる(正常)。
    """
    filters, s = _problem(B=1, H=16, W=12)
    clean = torch.rand_like(s)
    net = UnfoldedL1L1(filters, T=4, lam=0.1, mu=5.0, rho=4.0, per_layer=True, pad=4)
    loss = F.mse_loss(net(s), clean)
    loss.backward()
    for name in ["filters", "raw_mu", "raw_rho"]:
        grad = getattr(net, name).grad
        assert grad is not None and torch.isfinite(grad).all()
        assert (grad != 0).all(), name
    g_lam = net.raw_lam.grad
    assert torch.isfinite(g_lam).all()
    assert (g_lam[:-1] != 0).all()
    assert g_lam[-1] == 0


def test_forward_pads_and_crops():
    """forward = 反射パディング → T 層 → 切り取り。出力は入力と同じ形"""
    filters, s = _problem()
    net = UnfoldedL1L1(filters, T=3, lam=0.05, mu=5.0, rho=1.0)
    P = net.pad
    with torch.no_grad():
        out = net(s)
        _, Dx = net.unrolled(F.pad(s, (P, P, P, P), mode="reflect"))
    assert out.shape == s.shape
    assert torch.equal(out, Dx[..., P:-P, P:-P])


def test_project_filters():
    """射影後は平均 0・ノルム ≤ 1。もともと平均 0・ノルム < 1 のフィルタは変わらない"""
    g = torch.Generator().manual_seed(3)
    d = torch.randn(6, 7, 5, generator=g) + 0.5                 # 平均が 0 でない・ノルムが大きい
    small = torch.randn(7, 5, generator=g)
    small = small - small.mean()
    small = 0.5 * small / small.norm()                            # 平均 0・ノルム 0.5
    d[0] = small
    p = project_filters(d)
    assert p.mean(dim=(1, 2)).abs().max() < 1e-12
    assert (p.flatten(1).norm(dim=1) <= 1 + 1e-12).all()
    assert torch.allclose(p[0], small, atol=1e-12)


def test_project_method_updates_parameter():
    """project_() でネットワークのフィルタ(パラメータ)が射影される"""
    filters, _ = _problem()
    net = UnfoldedL1L1(filters * 100, T=2)                        # わざとノルムを大きくする
    net.project_()
    assert (net.filters.flatten(1).norm(dim=1) <= 1 + 1e-12).all()
    assert net.filters.mean(dim=(1, 2)).abs().max() < 1e-12


def test_forward_without_padding():
    """pad = 0 なら、パディングも切り取りもしない(以前は空のテンソルを返していた。コードレビューの指摘)"""
    filters, s = _problem()
    net = UnfoldedL1L1(filters, T=3, lam=0.05, mu=5.0, rho=1.0, pad=0)
    with torch.no_grad():
        out = net(s)
        _, Dx = net.unrolled(s)
    assert out.shape == s.shape
    assert torch.equal(out, Dx)
