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


def admm_l1l1(s, Dhat, lam, rho, n_iter, log_every=10, mu=0.0, wl1=None, wgr=None,
              eps_abs=None, eps_rel=None):
    """min_x ‖Dx − s‖₁ + λ Σ_m w_m ‖x_m‖₁ + (μ/2) Σ_i ‖G_i (Σ_m g_m x_m)‖² を ADMM で解く。

    補助変数: z0 = Dx − s、z1 = x
    s: (B, 1, H, W)、Dhat: (K, H, W)
    n_iter: 反復回数(収束判定を使うときは最大の反復回数)
    wl1: (K,) 各係数マップの L1 の重み(省略時はすべて 1)
    wgr: (K,) 各係数マップの勾配ペナルティの重み(省略時はすべて 0)
         例: 先頭のフィルタを「中心だけ 1」のインパルスにして wl1[0]=0, wgr[0]=1 とすると、
             そのマップ x_0 が画像の低周波成分(滑らかな部分)を表す。
    eps_abs, eps_rel: 収束判定の絶対・相対の許容誤差(Boyd ら 2011, 3.3.1 節)。
         どちらも None(既定)なら判定せず、n_iter 回すべて回す(従来どおり)。
         片方だけ渡したときは、もう片方を 0 とする。
         制約を [D; I] x − [z0; z1] = [s; 0] と見て、次の両方を満たしたら止める:
             主残差 ‖r‖ = √(‖Dx − s − z0‖² + ‖x − z1‖²) ≤ ε_pri
             双対残差 ‖sd‖ = ρ ‖Dᵀ(z0 − z0_前回) + (z1 − z1_前回)‖ ≤ ε_dual
             ε_pri  = √p · eps_abs + eps_rel · max(‖[Dx; x]‖, ‖[z0; z1]‖, ‖s‖)  (p: 制約の要素数)
             ε_dual = √n · eps_abs + eps_rel · ρ ‖Dᵀu0 + u1‖                    (n: x の要素数)
         バッチ (B > 1) のときは、バッチ全体で 1 つの残差として判定する。
    返り値: x (B, K, H, W)、再構成画像 Dx (B, 1, H, W)、ログ history
         history の値はすべてリストで、log_every 回ごと・最後の 1 回に記録する:
             "iter": 何回目の反復か(0 始まり)。実際に回った回数は history["iter"][-1] + 1
             "obj", "r0", "r1", "u0_max", "u1_max": 従来と同じ
             "s": 双対残差 ‖sd‖
             "eps_pri", "eps_dual": 許容誤差(収束判定を使うときだけ)
    """
    from src.ops import apply_D, apply_Dt, soft_threshold, grad_fft_sq
    if n_iter < 1:
        raise ValueError("n_iter は 1 以上にする")
    B, _, H, W = s.shape
    K = Dhat.shape[0]
    rdt = Dhat.real.dtype
    wl1 = torch.ones(K, dtype=rdt, device=s.device) if wl1 is None else torch.as_tensor(wl1, dtype=rdt, device=s.device)
    wgr = torch.zeros(K, dtype=rdt, device=s.device) if wgr is None else torch.as_tensor(wgr, dtype=rdt, device=s.device)

    # x の更新で使う対角成分 Λ = I + (μ/ρ) w_gr GᵀG(周波数ごと)
    g2 = grad_fft_sq(H, W, device=s.device, dtype=rdt)                   # (H, W)
    diag = 1 + (mu / rho) * wgr[:, None, None] * g2[None]             # (K, H, W)
    thr1 = (lam / rho) * wl1[None, :, None, None]                     # (1, K, 1, 1)

    x = s.new_zeros(B, K, H, W)
    Dx = s.new_zeros(B, 1, H, W)
    z0 = s.new_zeros(B, 1, H, W)
    u0 = s.new_zeros(B, 1, H, W)
    z1 = s.new_zeros(B, K, H, W)
    u1 = s.new_zeros(B, K, H, W)

    # 収束判定の準備
    check = eps_abs is not None or eps_rel is not None
    e_abs = 0.0 if eps_abs is None else eps_abs
    e_rel = 0.0 if eps_rel is None else eps_rel
    n_x = B * K * H * W                    # x の要素数
    n_r = n_x + B * H * W                  # 制約 [Dx − s − z0; x − z1] の要素数
    s_norm = s.norm().item()

    def dual_residual(z0_old, z1_old):
        """双対残差 ‖sd‖ = ρ ‖Dᵀ(z0 − z0_前回) + (z1 − z1_前回)‖"""
        return rho * (apply_Dt(z0 - z0_old, Dhat) + (z1 - z1_old)).norm().item()

    def eps_pri_of():
        ax = (Dx.norm() ** 2 + x.norm() ** 2).sqrt().item()        # ‖[Dx; x]‖
        z = (z0.norm() ** 2 + z1.norm() ** 2).sqrt().item()        # ‖[z0; z1]‖
        return n_r ** 0.5 * e_abs + e_rel * max(ax, z, s_norm)

    def eps_dual_of():
        return n_x ** 0.5 * e_abs + e_rel * rho * (apply_Dt(u0, Dhat) + u1).norm().item()

    history = {"iter": [], "obj": [], "r0": [], "r1": [], "s": [], "u0_max": [], "u1_max": []}
    if check:
        history["eps_pri"] = []
        history["eps_dual"] = []

    for k in range(n_iter):
        z0_old, z1_old = z0, z1               # 双対残差のために前回の z を覚えておく(コピーは不要)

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

        # --- 収束判定 ---
        # 主残差は FFT なしで計算できるので毎回調べる。
        # 双対残差(FFT が要る)は、主残差が許容誤差を下回ったときだけ計算する。
        stop = False
        if check:
            r0 = (Dx - s - z0).norm().item()
            r1 = (x - z1).norm().item()
            eps_pri = eps_pri_of()
            if (r0 ** 2 + r1 ** 2) ** 0.5 <= eps_pri:
                stop = dual_residual(z0_old, z1_old) <= eps_dual_of()

        # --- ログ ---
        if k % log_every == 0 or k == n_iter - 1 or stop:
            xhat2 = torch.fft.fft2(x).abs() ** 2
            grad_term = (mu / 2) * (wgr[None, :, None, None] * g2 * xhat2).sum().item() / (H * W)
            history["iter"].append(k)
            history["obj"].append(
                ((Dx - s).abs().sum() + lam * (wl1[None, :, None, None] * x.abs()).sum()).item() + grad_term)
            history["r0"].append((Dx - s - z0).norm().item())
            history["r1"].append((x - z1).norm().item())
            history["s"].append(dual_residual(z0_old, z1_old))
            history["u0_max"].append(u0.abs().max().item())                       # ≤ 1/ρ のはず
            history["u1_max"].append(u1.abs().max().item())     # ≤ λ/ρ·max(w) のはず
            if check:
                history["eps_pri"].append(eps_pri)
                history["eps_dual"].append(eps_dual_of())

        if stop:
            break

    return x, Dx, history

def admm_l2(s, Dhat, lam, rho, n_iter, mu=0.0, wl1=None, wgr=None):
    """min_x ½‖Dx − s‖₂² + λ Σ_m w_m ‖x_m‖₁ + (μ/2) Σ_m w_gr,m ‖∇x_m‖² を ADMM で解く(L2 データ項)。

    補助変数は z1 = x だけ(データ項が 2 乗なので z0 は要らない)。双対変数 u1 はスケール付き(= 乗数/ρ)。
        x  : (DᵀD + ρI + μ diag(w_gr) GᵀG) x = Dᵀs + ρ(z1 − u1)
        z1 = S_{λ w/ρ}(x + u1)
        u1 ← u1 + x − z1
    s: (B, 1, H, W)、Dhat: (K, H, W)、wl1・wgr: (K,)(省略時は w = 1、w_gr = 0)
    例(Wohlberg [1] の Cn. A):フィルタを [インパルス(低周波用), インパルス(ノイズ用), 辞書…] にして
        wl1 = [0, α, 1, …]、wgr = [1, 0, 0, …]。復元画像は Dx からノイズ用マップ x_1 を引いたもの。
    返り値: x (B, K, H, W)、Dx (B, 1, H, W)(どちらも最後の反復の x から計算)
    """
    from src.ops import apply_D, apply_Dt, soft_threshold, grad_fft_sq
    if n_iter < 1:
        raise ValueError("n_iter は 1 以上にする")
    if rho <= 0:
        raise ValueError("rho は正にする")
    B, _, H, W = s.shape
    K = Dhat.shape[0]
    rdt = Dhat.real.dtype
    wl1 = torch.ones(K, dtype=rdt, device=s.device) if wl1 is None else torch.as_tensor(wl1, dtype=rdt, device=s.device)
    wgr = torch.zeros(K, dtype=rdt, device=s.device) if wgr is None else torch.as_tensor(wgr, dtype=rdt, device=s.device)
    if wl1.shape != (K,) or wgr.shape != (K,):
        raise ValueError(f"wl1・wgr の形は ({K},) にする")

    g2 = grad_fft_sq(H, W, device=s.device, dtype=rdt)
    diag = rho + mu * wgr[:, None, None] * g2[None]                  # Λ = ρI + μ w_gr GᵀG (K, H, W)
    thr1 = (lam / rho) * wl1[None, :, None, None]
    Dts = apply_Dt(s, Dhat)                                           # Dᵀs は毎回同じなので先に計算

    z1 = s.new_zeros(B, K, H, W)
    u1 = s.new_zeros(B, K, H, W)
    for _ in range(n_iter):
        x = solve_x(Dts + rho * (z1 - u1), Dhat, diag)
        z1 = soft_threshold(x + u1, thr1)
        u1 = u1 + x - z1
    return x, apply_D(x, Dhat)
