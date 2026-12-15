import torch
import torch.nn.functional as F

from src.ops import filters_to_fft, apply_D, soft_threshold, apply_Dt

torch.set_default_dtype(torch.float64)

def _random_problem(B=2, K=8, H=32, W=24, h=7, w=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    filters = torch.randn(K, h, w, generator=g)
    x = torch.randn(B, K, H, W, generator=g)
    y = torch.randn(B, 1, H, W, generator=g)
    return filters, x, y


def test_adjoint():
    """随伴テスト: <Dx, y> = <x, Dᵀy>"""
    filters, x, y = _random_problem()
    Dhat = filters_to_fft(filters, 32, 24)
    lhs = (apply_D(x, Dhat) * y).sum()
    rhs = (x * apply_Dt(y, Dhat)).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-10, atol=1e-10)


def test_shapes():
    filters, x, y = _random_problem()
    Dhat = filters_to_fft(filters, 32, 24)
    assert Dhat.shape == (8, 32, 24)
    assert apply_D(x, Dhat).shape == (2, 1, 32, 24)
    assert apply_Dt(y, Dhat).shape == (2, 8, 32, 24)


def test_delta_filter_is_identity():
    """中心だけ 1 のフィルタなら D x = x (中心合わせが正しいことの確認)"""
    delta = torch.zeros(1, 7, 7)
    delta[0, 3, 3] = 1.0
    x = torch.randn(1, 1, 16, 16)
    Dhat = filters_to_fft(delta, 16, 16)
    assert torch.allclose(apply_D(x, Dhat), x, atol=1e-12)


def test_matches_circular_convolution():
    """FFT 版の D が、巡回パディング付きの空間畳み込みと一致する"""
    filters, x, _ = _random_problem(B=1, K=3, H=20, W=20, h=5, w=5)
    Dhat = filters_to_fft(filters, 20, 20)
    out_fft = apply_D(x, Dhat)

    # conv2d は相関なのでフィルタを反転して畳み込みにする
    weight = torch.flip(filters, dims=(1,2)).unsqueeze(0) # (1, K, h, w)
    x_pad = F.pad(x, (2,2,2,2), mode="circular")
    out_conv = F.conv2d(x_pad, weight)
    assert torch.allclose(out_fft, out_conv, atol=1e-10)


def test_soft_threshold():
    v = torch.tensor([-2.0, -0.5 , 0.0, 0.5, 2.0])
    expected = torch.tensor([-1.0, 0.0, 0.0, 0.0, 1.0])
    assert torch.equal(soft_threshold(v,1.0),expected)

def test_matches_definition_even_and_odd_filters():
    """偶数(12×12、本番の辞書と同じ)・奇数の大きさのフィルタで、FFT 版の D が定義どおりの巡回畳み込み
    (Dx)[n] = Σ_a d[a] x[n − a + c](c = h//2, w//2 が中心)と一致する(コードレビュー 2026-12-15 の指摘)"""
    for h, w in [(12, 12), (7, 5), (4, 6)]:
        filters, x, _ = _random_problem(B=1, K=2, H=20, W=18, h=h, w=w)
        out_fft = apply_D(x, filters_to_fft(filters, 20, 18))
        out_def = torch.zeros(1, 1, 20, 18)
        for k in range(2):
            for a in range(h):
                for b in range(w):
                    out_def += filters[k, a, b] * torch.roll(x[:, k:k + 1], shifts=(a - h // 2, b - w // 2), dims=(2, 3))
        assert torch.allclose(out_fft, out_def, atol=1e-10), (h, w)


def test_grad_fft_sq_dtype():
    """dtype を指定すると、既定の dtype が float32 でもその精度で計算する(コードレビューの指摘)"""
    from src.ops import grad_fft_sq
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        g = grad_fft_sq(8, 6, dtype=torch.float64)
    finally:
        torch.set_default_dtype(old)
    assert g.dtype == torch.float64
    assert torch.equal(g, grad_fft_sq(8, 6))                  # 倍精度で計算したものと完全に同じ
