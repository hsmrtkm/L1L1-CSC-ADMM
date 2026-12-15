"""従来 ADMM による L1-L1 CSC のインパルスノイズ除去を 1 枚の画像で試す

実行例(リポジトリの一番上で):
    python -m experiments.run_baseline --image data/camera.png --rate 0.3 --lam 2.5 --mu 10

低周波成分はモデルの中で推定する(Wohlberg, IVMSP 2016 / SPORCO の ConvL1L1Grd と同じ考え方):
    辞書の先頭に「中心だけ 1」のインパルスフィルタを加え、その係数マップ x_0 には
    L1 をかけず(重み 0)、代わりに勾配の 2 乗ペナルティ (μ/2)‖∇x_0‖² をかける。
    x_0 は滑らかな成分(低周波)を、残りのフィルタは高周波成分を表す。
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")                      # 画面のないサーバーでも図を保存できるようにする
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.ndimage import median_filter

from src.admm import admm_l1l1
from src.noise import add_salt_and_pepper
from src.ops import filters_to_fft
from src.utils import load_dictionary, load_gray_image, psnr, save_image, ssim


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="入力画像のパス")
    p.add_argument("--dict", default="dictionaries/G_12x12x36_proj.npy", help="辞書 (K, h, w) の .npy(射影済み。学習・評価と同じ)")
    p.add_argument("--rate", type=float, default=0.3, help="インパルスノイズの割合")
    p.add_argument("--lam", type=float, default=2.5, help="L1 正則化パラメータ λ")
    p.add_argument("--mu", type=float, default=10.0, help="低周波マップの勾配ペナルティ μ")
    p.add_argument("--rho", type=float, default=10.0, help="ADMM のペナルティ ρ")
    p.add_argument("--n_iter", type=int, default=200, help="反復回数(収束判定を使うときは最大の反復回数)")
    p.add_argument("--eps_abs", type=float, default=None, help="収束判定の絶対許容誤差(省略時は判定しない)")
    p.add_argument("--eps_rel", type=float, default=None, help="収束判定の相対許容誤差(省略時は判定しない)")
    p.add_argument("--seed", type=int, default=0, help="ノイズの乱数の種")
    p.add_argument("--device", default=None, help="cuda / cpu(省略時は GPU があれば cuda)")
    p.add_argument("--out", default="results/baseline", help="結果の保存先")
    return p.parse_args()


def median(img, size):
    """メディアンフィルタ(比較用)。img: (1, 1, H, W)"""
    out = median_filter(img.squeeze().cpu().numpy(), size=size, mode="reflect")
    return torch.from_numpy(out).to(img)[None, None]


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    # 1. 画像の読み込みとノイズ付加
    clean = load_gray_image(args.image).to(device)
    noisy, _ = add_salt_and_pepper(clean, args.rate, seed=args.seed)

    # 2. 辞書の先頭に低周波用のインパルスフィルタを加える
    filters = load_dictionary(args.dict).to(device)
    K0, h, w = filters.shape
    delta = torch.zeros(1, h, w, device=device)
    delta[0, h // 2, w // 2] = 1.0                       # 中心だけ 1 → D x_0 = x_0
    filters = torch.cat([delta, filters])
    wl1 = torch.tensor([0.0] + [1.0] * K0)               # x_0 には L1 をかけない
    wgr = torch.tensor([1.0] + [0.0] * K0)               # x_0 にだけ勾配ペナルティ

    # 3. 境界の影響を減らすため、フィルタの大きさ分だけ反射パディングする
    P = max(h, w)
    s_pad = F.pad(noisy, (P, P, P, P), mode="reflect")
    Dhat = filters_to_fft(filters, *s_pad.shape[-2:])

    # 4. ADMM で解く
    t0 = time.time()
    x, Dx, hist = admm_l1l1(s_pad, Dhat, lam=args.lam, rho=args.rho, n_iter=args.n_iter,
                            mu=args.mu, wl1=wl1, wgr=wgr, eps_abs=args.eps_abs, eps_rel=args.eps_rel)
    elapsed = time.time() - t0
    n_run = hist["iter"][-1] + 1                          # 実際に回った反復回数
    if "eps_pri" in hist:                                 # 収束判定を使ったとき
        r_last = (hist["r0"][-1] ** 2 + hist["r1"][-1] ** 2) ** 0.5
        converged = r_last <= hist["eps_pri"][-1] and hist["s"][-1] <= hist["eps_dual"][-1]
    else:
        converged = None                                  # 判定していない

    # 5. パディングを切り取る
    restored = Dx[..., P:-P, P:-P]
    lowfreq = x[:, :1, P:-P, P:-P]                        # 低周波成分 x_0
    highfreq = restored - lowfreq                         # 学習済み辞書が表す高周波成分

    # 6. 評価(比較としてメディアンフィルタも計算)
    results = {
        "noisy":    (psnr(noisy, clean), ssim(noisy, clean)),
        "median3":  (psnr(median(noisy, 3), clean), ssim(median(noisy, 3), clean)),
        "median5":  (psnr(median(noisy, 5), clean), ssim(median(noisy, 5), clean)),
        "csc_admm": (psnr(restored, clean), ssim(restored, clean)),
    }
    print(f"rate={args.rate}  lam={args.lam}  mu={args.mu}  rho={args.rho}  n_iter={args.n_iter}  ({elapsed:.1f} s, {device})")
    if converged is not None:
        print(f"収束判定: {'収束' if converged else '未収束(最大回数に到達)'}  反復回数 {n_run}")
    print(f"{'method':10s} {'PSNR[dB]':>9s} {'SSIM':>7s}")
    for name, (p, q) in results.items():
        print(f"{name:10s} {p:9.2f} {q:7.4f}")

    # 7. 保存
    save_image(noisy, f"{args.out}/noisy.png")
    save_image(restored, f"{args.out}/restored.png")
    save_image(median(noisy, 5), f"{args.out}/median5.png")
    save_image(lowfreq, f"{args.out}/lowfreq.png")
    save_image(highfreq + 0.5, f"{args.out}/highfreq.png")    # 負の値もあるので 0.5 を足して表示
    with open(f"{args.out}/results.json", "w") as f:
        json.dump({"args": vars(args), "time_sec": elapsed, "n_iter_run": n_run,
                   "converged": converged, "results": results}, f, indent=2)

    it = hist["iter"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(it, hist["obj"])
    ax[0].set_title("objective")
    ax[1].semilogy(it, hist["r0"], label="r0 (primal)")
    ax[1].semilogy(it, hist["r1"], label="r1 (primal)")
    ax[1].semilogy(it, hist["s"], label="s (dual)")
    if "eps_pri" in hist:                                 # 許容誤差も点線で描く
        ax[1].semilogy(it, hist["eps_pri"], "k--", lw=0.8, label="eps_pri")
        ax[1].semilogy(it, hist["eps_dual"], "k:", lw=0.8, label="eps_dual")
    ax[1].set_title("residuals")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(f"{args.out}/convergence.png", dpi=150)


if __name__ == "__main__":
    main()