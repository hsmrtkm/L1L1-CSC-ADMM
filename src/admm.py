import torch


def solve_x(b: torch.Tensor, Dhat: torch.Tensor, diag: torch.Tensor = None) -> torch.Tensor:
    """(DᵀD + Λ) x = b を解く。 b: (B, K, H, W) 実数 → x: (B, K, H, W) 実数

    Λ は周波数ごとの対角行列で、diag にその対角成分 (K, H, W) を実数で渡す。
    diag を省略すると Λ = I(勾配ペナルティなしの場合)。
    各周波数で「対角 + ランク1」なので、Sherman–Morrison で O(K) で解ける:
        (Λ + aᴴa)⁻¹ b = Λ⁻¹b − Λ⁻¹aᴴ (a Λ⁻¹ b) / (1 + a Λ⁻¹ aᴴ)
    """
    bhat = torch.fft.fft2(b)
    a = Dhat.unsqueeze(0)                                   # (1, K, H, W)
    if diag is None:
        inv = torch.ones_like(Dhat.real).unsqueeze(0)       # Λ⁻¹ = I
    else:
        inv = (1.0 / diag).unsqueeze(0)                     # (1, K, H, W)
    c = inv * bhat                                          # Λ⁻¹ b̂
    ac = (a * c).sum(dim=1, keepdim=True)                   # a Λ⁻¹ b̂  (B, 1, H, W)
    aia = (inv * a.abs() ** 2).sum(dim=1, keepdim=True)     # a Λ⁻¹ aᴴ (1, 1, H, W)
    xhat = c - inv * a.conj() * ac / (1 + aia)
    return torch.fft.ifft2(xhat).real


def admm_l1l1(s, Dhat, lam, rho, n_iter, log_every=10, mu=0.0, wl1=None, wgr=None):
    """min_x ‖Dx − s‖₁ + λ Σ_m w_m ‖x_m‖₁ + (μ/2) Σ_i ‖G_i (Σ_m g_m x_m)‖² を ADMM で解く。

    補助変数: z0 = Dx − s、z1 = x
    s: (B, 1, H, W)、Dhat: (K, H, W)
    wl1: (K,) 各係数マップの L1 の重み(省略時はすべて 1)
    wgr: (K,) 各係数マップの勾配ペナルティの重み(省略時はすべて 0)
         例: 先頭のフィルタを「中心だけ 1」のインパルスにして wl1[0]=0, wgr[0]=1 とすると、
             そのマップ x_0 が画像の低周波成分(滑らかな部分)を表す。
    返り値: x (B, K, H, W)、再構成画像 Dx (B, 1, H, W)、ログ history
    """
    from src.ops import apply_D, apply_Dt, soft_threshold, grad_fft_sq
    B, _, H, W = s.shape
    K = Dhat.shape[0]
    rdt = Dhat.real.dtype
    wl1 = torch.ones(K, dtype=rdt, device=s.device) if wl1 is None else torch.as_tensor(wl1, dtype=rdt, device=s.device)
    wgr = torch.zeros(K, dtype=rdt, device=s.device) if wgr is None else torch.as_tensor(wgr, dtype=rdt, device=s.device)

    # x の更新で使う対角成分 Λ = I + (μ/ρ) w_gr GᵀG(周波数ごと)
    g2 = grad_fft_sq(H, W, device=s.device).to(rdt)                   # (H, W)
    diag = 1 + (mu / rho) * wgr[:, None, None] * g2[None]             # (K, H, W)
    thr1 = (lam / rho) * wl1[None, :, None, None]                     # (1, K, 1, 1)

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
        x = solve_x(b, Dhat, diag)

        # --- z の更新 ---
        Dx = apply_D(x, Dhat)
        z0 = soft_threshold(Dx - s + u0, 1 / rho)
        z1 = soft_threshold(x + u1, thr1)          # しきい値はマップごと(w=0 なら縮小しない)

        # --- u の更新 ---
        u0 = u0 + Dx - s - z0
        u1 = u1 + x - z1

        # --- ログ ---
        if k % log_every == 0 or k == n_iter - 1:
            xhat2 = torch.fft.fft2(x).abs() ** 2
            grad_term = (mu / 2) * (wgr[None, :, None, None] * g2 * xhat2).sum().item() / (H * W)
            history["obj"].append(
                ((Dx - s).abs().sum() + lam * (wl1[None, :, None, None] * x.abs()).sum()).item() + grad_term)
            history["r0"].append((Dx - s - z0).norm().item())
            history["r1"].append((x - z1).norm().item())
            history["u0_max"].append(u0.abs().max().item())                       # ≤ 1/ρ のはず
            history["u1_max"].append(u1.abs().max().item())     # ≤ λ/ρ·max(w) のはず

    return x, Dx, history