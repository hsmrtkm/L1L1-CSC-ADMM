"""L1-L1 CSC の ADMM を T 層に展開したネットワーク(深層展開)

1 層 = ADMM の 1 反復(x → z → u)。更新式は src/admm.py の admm_l1l1 と同じ:
    x  : (DᵀD + Λ) x = Dᵀ(z0 + s − u0) + (z1 − u1)、 Λ = I + (μ/ρ) diag(β) GᵀG
    z0 = S_{1/ρ}(Dx − s + u0)、 z1_m = S_{λ w_m/ρ}(x_m + u1_m)
    u0 ← u0 + Dx − s − z0、 u1 ← u1 + x − z1
学習するもの: 層ごと(または全層共有)の λ・μ・ρ(Softplus で正に保つ。ρ は ρ_min + Softplus で下限付き)と、全層共有の辞書フィルタ。
固定するもの: 先頭のインパルスフィルタ(x0 用)、w = [0, 1, …, 1]、β = [1, 0, …, 0]。

学習前(初期値のまま)のネットワークは、同じ値で n_iter = T 回回した admm_l1l1 と一致する。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.admm import solve_x
from src.ops import apply_D, apply_Dt, filters_to_fft, grad_fft_sq, soft_threshold


def inv_softplus(v: float) -> float:
    """Softplus の逆関数 log(e^v − 1)。v > 0。大きな v でも桁あふれしない書き方にしている"""
    return v + math.log(-math.expm1(-v))


def project_filters(d: torch.Tensor) -> torch.Tensor:
    """フィルタ (M, h, w) を「平均 0」→「‖d_m‖ ≤ 1」の順に射影する(各フィルタごと)

    ノルムが 1 以下のフィルタは(平均を引く以外)変えない。順番を逆にするとノルム条件が崩れることがある。
    """
    d = d - d.mean(dim=(1, 2), keepdim=True)
    norm = d.flatten(1).norm(dim=1)
    return d / torch.clamp(norm, min=1.0)[:, None, None]


class UnfoldedL1L1(nn.Module):
    """ADMM の深層展開ネットワーク

    filters   : (M, h, w) 辞書フィルタの初期値(例: G_12x12x36_proj.npy)。学習される
    T         : 層の数
    lam, mu, rho: λ・μ・ρ の初期値(全層同じ値から始める)
    per_layer : True なら λ・μ・ρ を層ごとに持つ(T 個)。False なら全層で 1 個を共有
    pad       : forward で入力に付ける反射パディングの幅。None ならフィルタの大きさ max(h, w)
    rho_min   : ρ の下限(学習しても ρ = rho_min + Softplus(raw) > rho_min)。0 なら下限なし(従来どおり)。
                L2 版で ρ が小さくなりすぎ、学習パッチより大きな画像で崩れたため追加(2026-12-25)
    """

    def __init__(self, filters, T=10, lam=2.5, mu=10.0, rho=10.0, per_layer=True, pad=None, rho_min=0.0):
        super().__init__()
        if T < 1:
            raise ValueError("T は 1 以上にする")
        if rho_min < 0 or rho <= rho_min:
            raise ValueError(f"0 ≤ rho_min < rho にする(rho={rho}, rho_min={rho_min})")
        self.rho_min = float(rho_min)
        M, h, w = filters.shape
        dt, dev = filters.dtype, filters.device                        # 作るものはすべて filters と同じ dtype・デバイスに
        self.T = T
        self.pad = max(h, w) if pad is None else pad

        self.filters = nn.Parameter(filters.clone())                  # 学習する辞書 (M, h, w)
        delta = torch.zeros(1, h, w, dtype=dt, device=dev)
        delta[0, h // 2, w // 2] = 1.0                                 # 中心だけ 1 → D x0 = x0
        self.register_buffer("delta", delta)                           # 固定(学習しない)
        self.register_buffer("wl1", torch.tensor([0.0] + [1.0] * M, dtype=dt, device=dev))   # x0 には L1 なし
        self.register_buffer("wgr", torch.tensor([1.0] + [0.0] * M, dtype=dt, device=dev))   # x0 にだけ勾配ペナルティ

        # Softplus を通す前の値(学習する変数)。Softplus(raw) が初期値になるように逆関数で決める
        n = T if per_layer else 1
        self.raw_lam = nn.Parameter(torch.full((n,), inv_softplus(lam), dtype=dt, device=dev))
        self.raw_mu = nn.Parameter(torch.full((n,), inv_softplus(mu), dtype=dt, device=dev))
        self.raw_rho = nn.Parameter(torch.full((n,), inv_softplus(rho - self.rho_min), dtype=dt, device=dev))

    def params_of_layer(self, k):
        """k 層目の (λ, μ, ρ)。全層共有なら k によらず同じ値。ρ は rho_min より大きい"""
        i = k if self.raw_lam.numel() > 1 else 0
        return F.softplus(self.raw_lam[i]), F.softplus(self.raw_mu[i]), self.rho_min + F.softplus(self.raw_rho[i])

    def all_filters(self):
        """インパルスフィルタ + 学習する辞書 = (M + 1, h, w)"""
        return torch.cat([self.delta, self.filters])

    def unrolled(self, s):
        """パディング済みの s (B, 1, H, W) に T 層の ADMM をかける。返り値: x (B, K, H, W)、Dx (B, 1, H, W)"""
        B, _, H, W = s.shape
        Dhat = filters_to_fft(self.all_filters(), H, W)               # フィルタは全層共有なので 1 回だけ
        K = Dhat.shape[0]
        g2 = grad_fft_sq(H, W, device=s.device, dtype=s.dtype)
        wl1 = self.wl1[None, :, None, None]

        z0 = s.new_zeros(B, 1, H, W)
        u0 = s.new_zeros(B, 1, H, W)
        z1 = s.new_zeros(B, K, H, W)
        u1 = s.new_zeros(B, K, H, W)

        for k in range(self.T):
            lam, mu, rho = self.params_of_layer(k)
            diag = 1 + (mu / rho) * self.wgr[:, None, None] * g2[None]

            # --- x の更新 ---
            b = apply_Dt(z0 + s - u0, Dhat) + (z1 - u1)
            x = solve_x(b, Dhat, diag)
            # --- z の更新 ---
            Dx = apply_D(x, Dhat)
            z0 = soft_threshold(Dx - s + u0, 1 / rho)
            z1 = soft_threshold(x + u1, (lam / rho) * wl1)
            # --- u の更新 ---
            u0 = u0 + Dx - s - z0
            u1 = u1 + x - z1

            # --- 次の層で ρ が変わるなら、スケール付きの u を直す(u = 乗数/ρ なので) ---
            if k < self.T - 1:
                rho_next = self.params_of_layer(k + 1)[2]
                u0 = u0 * (rho / rho_next)
                u1 = u1 * (rho / rho_next)

        return x, Dx

    def forward(self, s):
        """ノイズ画像 s (B, 1, H, W) → 復元画像 (B, 1, H, W)(反射パディング → T 層 → 切り取り)"""
        P = self.pad
        if P == 0:                                  # Dx[..., 0:-0] は空になるので切り取らない
            return self.unrolled(s)[1]
        s_pad = F.pad(s, (P, P, P, P), mode="reflect")
        _, Dx = self.unrolled(s_pad)
        return Dx[..., P:-P, P:-P]

    @torch.no_grad()
    def project_(self):
        """辞書フィルタを制約(平均 0、‖d_m‖ ≤ 1)へ射影する。学習の各ステップ(optimizer.step())の後に呼ぶ"""
        self.filters.copy_(project_filters(self.filters))


class UnfoldedL2(UnfoldedL1L1):
    """L2 データ項 + ノイズ用インパルスフィルタの ADMM を T 層に展開したネットワーク(比較手法。Wohlberg [1] の Cn. A)

    min ½‖Dx − s‖² + λ Σ_m w_m ‖x_m‖₁ + (μ/2)‖∇x_0‖²
    フィルタは [インパルス(低周波用 x_0), インパルス(ノイズ用 x_1), 辞書…]、w = [0, α, 1, …, 1]、β = [1, 0, …, 0]。
    1 層 = src/admm.py の admm_l2 の 1 反復:
        x  : (DᵀD + ρI + μ diag(β) GᵀG) x = Dᵀs + ρ(z1 − u1)
        z1 = S_{λ w/ρ}(x + u1)
        u1 ← u1 + x − z1
    復元画像 = Dx − x_1(ノイズ用マップの成分を除く)。
    学習するもの: L1 版と同じ λ・μ・ρ・辞書に加え、ノイズ用マップの重み α(層ごと、または全層共有)。
    ρ が小さすぎると、データ項からは区別できない 2 本のインパルス(低周波用とノイズ用)の分け方が不安定になり、
    学習パッチより大きな画像で崩れる(2026-12-23 の学習で確認)。そのため学習では rho_min で下限を付ける。
    ただし出力は最後の層の x から作るので、最後の層の λ・α は出力に効かず、勾配は 0(L1 版の λ も同じ)。
    学習前のネットワークは、同じ値で n_iter = T 回回した admm_l2 と一致する。
    """

    def __init__(self, filters, T=10, lam=0.1, mu=1.0, rho=1.0, alpha=1.0, per_layer=True, pad=None, rho_min=0.0):
        super().__init__(filters, T=T, lam=lam, mu=mu, rho=rho, per_layer=per_layer, pad=pad, rho_min=rho_min)
        M = filters.shape[0]
        dt, dev = filters.dtype, filters.device
        # 親クラスのバッファを置き換える(register_buffer で明示的に登録し直す)
        self.register_buffer("delta", torch.cat([self.delta, self.delta]))   # 低周波用とノイズ用(同じ形)
        self.register_buffer("wl1", torch.tensor([0.0, 0.0] + [1.0] * M, dtype=dt, device=dev))  # α は層ごとに足す
        self.register_buffer("wgr", torch.tensor([1.0, 0.0] + [0.0] * M, dtype=dt, device=dev))
        e = torch.zeros(M + 2, dtype=dt, device=dev)
        e[1] = 1.0
        self.register_buffer("e_noise", e)                             # ノイズ用マップの位置
        self.raw_alpha = nn.Parameter(torch.full((self.raw_lam.numel(),), inv_softplus(alpha), dtype=dt, device=dev))

    def alpha_of_layer(self, k):
        """k 層目の α。全層共有なら k によらず同じ値"""
        return F.softplus(self.raw_alpha[k if self.raw_alpha.numel() > 1 else 0])

    def unrolled(self, s):
        """パディング済みの s に T 層をかける。返り値: x (B, K, H, W)、復元画像 Dx − x_1 (B, 1, H, W)"""
        B, _, H, W = s.shape
        Dhat = filters_to_fft(self.all_filters(), H, W)
        K = Dhat.shape[0]
        g2 = grad_fft_sq(H, W, device=s.device, dtype=s.dtype)
        Dts = apply_Dt(s, Dhat)

        z1 = s.new_zeros(B, K, H, W)
        u1 = s.new_zeros(B, K, H, W)
        for k in range(self.T):
            lam, mu, rho = self.params_of_layer(k)
            w = self.wl1 + self.alpha_of_layer(k) * self.e_noise
            diag = rho + mu * self.wgr[:, None, None] * g2[None]
            x = solve_x(Dts + rho * (z1 - u1), Dhat, diag)
            z1 = soft_threshold(x + u1, (lam / rho) * w[None, :, None, None])
            u1 = u1 + x - z1
            if k < self.T - 1:                                          # ρ が変わるなら u を直す
                u1 = u1 * (rho / self.params_of_layer(k + 1)[2])

        return x, apply_D(x, Dhat) - x[:, 1:2]
