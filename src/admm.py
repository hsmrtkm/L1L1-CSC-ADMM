import torch

from src.ops import apply_D, apply_Dt, soft_threshold


def solve_x(b: torch.Tensor, Dhat: torch.Tensor) -> torch.Tensor:
    """(DᵀD + I) x = b を解く。 b: (B, K, H, W) 実数 → x: (B, K, H, W) 実数"""
    bhat = torch.fft.fft2(b)
    a = Dhat.unsqueeze(0)
    ab = (a * bhat).sum(dim=1,keepdim=True)
    a_norm2 = (a.abs() ** 2).sum(dim=1,keepdim=True)
    correction = (a.conj() * ab) / (1 + a_norm2)
    xhat = bhat - correction
    return torch.fft.ifft2(xhat).real


def admm_l1l1(s, Dhat, lam, rho, n_iter, log_every=10):
    """min_x ‖Dx - s‖₁ + λ‖x‖₁ を ADMM で解く。

    s: (B, 1, H, W)、Dhat: (K, H, W)
    補助変数: z0 = Dx - s、z1 = x
    返り値: x (B, K, H, W)、再構成画像 Dx (B, 1, H, W)、ログ history
    """
    B, _, H, W = s.shape
    K = Dhat.shape[0]

    # 初期化(すべて 0)
    x = s.new_zeros(B, K, H, W)
    Dx = s.new_zeros(B, 1, H, W)
    z0 = s.new_zeros(B, 1, H, W)
    u0 = s.new_zeros(B, 1, H, W)
    z1 = s.new_zeros(B, K, H, W)
    u1 = s.new_zeros(B, K, H, W)

    history = {"obj": [], "r0": [], "r1": [], "u0_max": [], "u1_max": []}

    for k in range(n_iter):
        # --- x の更新 ---
        b = apply_Dt(z0 + s - u0, Dhat) + (z1 - u1)
        x = solve_x(b, Dhat)

        # --- z の更新 ---
        Dx = apply_D(x, Dhat)   # この後 u の更新でも使い回す
        z0 = soft_threshold(Dx - s + u0, 1/rho) # Dx − s + u0 をしきい値 1/ρ でソフトしきい値
        z1 = soft_threshold(x + u1, lam/rho)    #x + u1 をしきい値 λ/ρ でソフトしきい値

        # --- u の更新 ---
        u0 = u0 + Dx - s - z0
        u1 = u1 + x - z1

        # --- ログ ---
        if k % log_every == 0 or k == n_iter - 1:
            history["obj"].append(((Dx - s).abs().sum() + lam * x.abs().sum()).item())
            history["r0"].append((Dx - s - z0).norm().item())   # 主残差
            history["r1"].append((x - z1).norm().item())
            history["u0_max"].append(u0.abs().max().item())     # < 1/ρ のはず
            history["u1_max"].append(u1.abs().max().item())     # < λ/ρ のはず

    return x, Dx, history