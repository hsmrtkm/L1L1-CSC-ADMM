"""GPU(CUDA)で CPU と同じ結果になるかのテスト

GPU がない環境(研究室 PC など)ではすべてスキップされる。Google Colab の GPU ランタイムで
    python -m pytest tests/test_gpu.py
を実行して確かめる。
"""

import pytest
import torch

from src.admm import admm_l1l1, admm_l2
from src.noise import add_salt_and_pepper
from src.ops import filters_to_fft
from src.unfolded import UnfoldedL1L1, UnfoldedL2
from test_unfolded import _problem          # 同じ tests/ フォルダのテスト用の問題を使う

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU(CUDA)がない")

# 倍精度で比べる(GPU と CPU では計算の順序が違うので、完全一致ではなく 1e-8 程度の差を許す)
torch.set_default_dtype(torch.float64)


def test_noise_same_on_gpu():
    """同じ seed なら、GPU 上の画像にも CPU と同じノイズが付く(評価のノイズを固定するため)"""
    img = torch.rand(1, 1, 32, 32)
    a, ma = add_salt_and_pepper(img, 0.3, seed=0)
    b, mb = add_salt_and_pepper(img.cuda(), 0.3, seed=0)
    assert b.is_cuda
    assert torch.equal(a, b.cpu()) and torch.equal(ma, mb.cpu())


def test_admm_l1l1_same_on_gpu():
    """従来 ADMM(勾配ペナルティ・収束判定あり)が GPU でも CPU と同じ結果になる"""
    filters, s = _problem()
    Dhat = filters_to_fft(filters, *s.shape[-2:])
    wl1 = [0.0] + [1.0] * 7
    wgr = [1.0] + [0.0] * 7
    kw = dict(lam=0.1, rho=4.0, n_iter=50, mu=5.0, wl1=wl1, wgr=wgr, eps_abs=1e-6, eps_rel=1e-3)
    x_c, Dx_c, h_c = admm_l1l1(s, Dhat, **kw)
    x_g, Dx_g, h_g = admm_l1l1(s.cuda(), Dhat.cuda(), **kw)
    assert x_g.is_cuda
    assert torch.allclose(x_g.cpu(), x_c, rtol=0, atol=1e-8)
    assert torch.allclose(Dx_g.cpu(), Dx_c, rtol=0, atol=1e-8)
    assert h_g["iter"] == h_c["iter"]


def test_unfolded_same_on_gpu():
    """深層展開ネットワークを .cuda() で移すと、出力も勾配も CPU と同じになる"""
    filters, s = _problem(H=16, W=12)
    net_c = UnfoldedL1L1(filters, T=4, lam=0.1, mu=5.0, rho=4.0, pad=4)
    net_g = UnfoldedL1L1(filters, T=4, lam=0.1, mu=5.0, rho=4.0, pad=4).cuda()

    loss_c = net_c(s).square().mean()
    loss_g = net_g(s.cuda()).square().mean()
    loss_c.backward()
    loss_g.backward()

    assert abs(loss_g.item() - loss_c.item()) < 1e-10
    for (name, p_c), (_, p_g) in zip(net_c.named_parameters(), net_g.named_parameters()):
        assert p_g.grad.is_cuda, name
        assert torch.allclose(p_g.grad.cpu(), p_c.grad, rtol=1e-6, atol=1e-10), name

    net_g.project_()                                  # 射影も GPU 上でそのまま動く
    assert net_g.filters.is_cuda


def test_admm_l2_same_on_gpu():
    """比較手法の admm_l2 が GPU でも CPU と同じ結果になる"""
    filters, s = _problem()
    delta = torch.zeros_like(filters[:1])
    delta[0, filters.shape[1] // 2, filters.shape[2] // 2] = 1.0       # 低周波用のインパルス
    Dhat = filters_to_fft(torch.cat([delta, filters]), *s.shape[-2:])
    kw = dict(lam=0.05, rho=1.0, n_iter=50, mu=0.3, wl1=[0.0, 0.5] + [1.0] * 7, wgr=[1.0] + [0.0] * 8)
    x_c, Dx_c = admm_l2(s, Dhat, **kw)
    x_g, Dx_g = admm_l2(s.cuda(), Dhat.cuda(), **kw)
    assert x_g.is_cuda
    assert torch.allclose(x_g.cpu(), x_c, rtol=0, atol=1e-8)
    assert torch.allclose(Dx_g.cpu(), Dx_c, rtol=0, atol=1e-8)


def test_unfolded_l2_same_on_gpu():
    """UnfoldedL2 を .cuda() で移すと、出力も勾配も CPU と同じになる。GPU 上のフィルタから直接作っても動く"""
    filters, s = _problem(H=16, W=12)
    kw = dict(T=4, lam=0.05, mu=0.3, rho=1.0, alpha=0.5, pad=4)
    net_c = UnfoldedL2(filters, **kw)
    net_g = UnfoldedL2(filters, **kw).cuda()
    loss_c = net_c(s).square().mean()
    loss_g = net_g(s.cuda()).square().mean()
    loss_c.backward()
    loss_g.backward()
    assert abs(loss_g.item() - loss_c.item()) < 1e-10
    for (name, p_c), (_, p_g) in zip(net_c.named_parameters(), net_g.named_parameters()):
        assert p_g.grad.is_cuda, name
        assert torch.allclose(p_g.grad.cpu(), p_c.grad, rtol=1e-6, atol=1e-10), name
    net_g.project_()
    with torch.no_grad():
        out = UnfoldedL2(filters.cuda(), **kw)(s.cuda())               # .cuda() を呼ばずに使う(コードレビュー M-3)
    assert torch.allclose(out.cpu(), net_c(s).detach(), rtol=0, atol=1e-8)


@pytest.mark.parametrize("first, second", [("cuda", "cpu"), ("cpu", "cuda")])
def test_resume_across_devices(tmp_path, first, second):
    """GPU で保存した学習を CPU で再開できる(逆も)。再開後の結果はデバイスを変えない場合とほぼ同じ"""
    import json
    from experiments.train_unfolded import main
    from test_train import _setup
    args = _setup(tmp_path)
    main(args + ["--epochs", "2", "--device", second, "--out", str(tmp_path / "ref")])
    main(args + ["--epochs", "1", "--device", first, "--out", str(tmp_path / "b")])
    main(args + ["--epochs", "2", "--device", second, "--out", str(tmp_path / "b"), "--resume"])
    ha = json.loads((tmp_path / "ref" / "history.json").read_text())
    hb = json.loads((tmp_path / "b" / "history.json").read_text())
    assert [v["epoch"] for v in hb["val"]] == [0, 1, 2]
    assert abs(ha["val"][-1]["psnr"]["0.3"] - hb["val"][-1]["psnr"]["0.3"]) < 1e-2
