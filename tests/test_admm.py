import torch

from src.ops import filters_to_fft, apply_D, apply_Dt
from src.admm import solve_x

# テストは誤差を小さくするため倍精度で行う
torch.set_default_dtype(torch.float64)


def _random_problem(B=2, K=8, H=32, W=24, h=7, w=5, seed=0):
    """ランダムな辞書と右辺 b を作る"""
    g = torch.Generator().manual_seed(seed)
    filters = torch.randn(K, h, w, generator=g)
    Dhat = filters_to_fft(filters, H, W)
    b = torch.randn(B, K, H, W, generator=g)
    return Dhat, b


def test_solve_x_shape_and_dtype():
    """出力が入力 b と同じ形の実数テンソルになる"""
    Dhat, b = _random_problem()
    x = solve_x(b, Dhat)
    assert x.shape == b.shape
    assert not torch.is_complex(x)


def test_solve_x_residual():
    """解いた x を代入すると (DᵀD + I) x = b に戻る"""
    Dhat, b = _random_problem()
    x = solve_x(b, Dhat)
    lhs = apply_Dt(apply_D(x, Dhat), Dhat) + x
    assert torch.allclose(lhs, b, atol=1e-8)


def test_solve_x_zero_dictionary():
    """辞書がすべて 0 なら D = 0 なので、方程式は x = b になる"""
    K, H, W = 4, 16, 16
    Dhat = filters_to_fft(torch.zeros(K, 5, 5), H, W)
    b = torch.randn(1, K, H, W)
    assert torch.allclose(solve_x(b, Dhat), b, atol=1e-12)


def test_solve_x_matches_dense_solve():
    """小さな問題で、行列を実際に作って解いた答えと一致する

    FFT や Sherman-Morrison を使わない、まったく別の方法での答え合わせ。
    """
    K, H, W = 3, 6, 5
    g = torch.Generator().manual_seed(1)
    Dhat = filters_to_fft(torch.randn(K, 3, 3, generator=g), H, W)
    n = K * H * W

    # D の行列を、単位ベクトルを1本ずつ通して列ごとに作る
    eye = torch.eye(n).reshape(n, 1, K, H, W)
    D = torch.stack([apply_D(e, Dhat).flatten() for e in eye], dim=1)  # (H*W, n)

    b = torch.randn(1, K, H, W, generator=g)
    x_dense = torch.linalg.solve(D.T @ D + torch.eye(n), b.flatten())
    x_fft = solve_x(b, Dhat).flatten()
    assert torch.allclose(x_fft, x_dense, atol=1e-8)


def test_solve_x_with_diag_matches_dense_solve():
    """対角 Λ ≠ I の場合も、行列を作って解いた答えと一致する(勾配ペナルティ付きの x 更新)"""
    from src.ops import grad_fft_sq
    K, H, W = 3, 6, 5
    g = torch.Generator().manual_seed(2)
    Dhat = filters_to_fft(torch.randn(K, 3, 3, generator=g), H, W)
    n = K * H * W

    # Λ = I + c·GᵀG を先頭のマップだけにかける
    wgr = torch.tensor([1.0, 0.0, 0.0])
    diag = 1 + 0.7 * wgr[:, None, None] * grad_fft_sq(H, W)[None]

    eye = torch.eye(n).reshape(n, 1, K, H, W)
    D = torch.stack([apply_D(e, Dhat).flatten() for e in eye], dim=1)
    # Λ も行列として作る(周波数領域の対角を空間領域に戻す)
    L = torch.stack([
        torch.fft.ifft2(diag * torch.fft.fft2(e[0])).real.flatten() for e in eye
    ], dim=1)

    b = torch.randn(1, K, H, W, generator=g)
    x_dense = torch.linalg.solve(D.T @ D + L, b.flatten())
    x_fft = solve_x(b, Dhat, diag).flatten()
    assert torch.allclose(x_fft, x_dense, atol=1e-8)


def test_grad_fft_sq_matches_finite_difference():
    """grad_fft_sq が、巡回差分 GᵀG を FFT で掛けたものと一致する"""
    from src.ops import grad_fft_sq
    H, W = 8, 6
    x = torch.randn(H, W)
    gy = torch.roll(x, -1, dims=0) - x
    gx = torch.roll(x, -1, dims=1) - x
    GtGx = (torch.roll(gy, 1, dims=0) - gy) + (torch.roll(gx, 1, dims=1) - gx)
    via_fft = torch.fft.ifft2(grad_fft_sq(H, W) * torch.fft.fft2(x)).real
    assert torch.allclose(GtGx, via_fft, atol=1e-10)