"""従来 ADMM(L1-L1 CSC)の λ・μ を、深層展開と同じ検証用画像で選び直す(格子探索)

    python -m experiments.tune_admm --rate 0.3 --out results/tune_admm_r30

検証用画像・ノイズは experiments/train_unfolded.py の検証と同じ
(Train400 から split_seed で n_val 枚を選び、画像 i に seed = val_seed + i のノイズ)。
PSNR は 1 枚ずつ計算して平均する(train_unfolded.py の検証と同じ)。
保存するもの(--out):results.json(全組み合わせの PSNR と最良の λ・μ)
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from src.admm import admm_l1l1
from src.data import list_images, load_gray_uint8, split_train_val
from src.noise import add_salt_and_pepper
from src.ops import filters_to_fft
from src.utils import load_dictionary, psnr_mean


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="従来 ADMM の λ・μ の格子探索(検証用画像)")
    p.add_argument("--train_dir", default="data/Train400", help="学習用画像のフォルダ(ここから検証用を分ける)")
    p.add_argument("--n_val", type=int, default=10, help="検証用の枚数(train_unfolded.py と同じにする)")
    p.add_argument("--split_seed", type=int, default=0, help="学習用・検証用に分ける乱数の種")
    p.add_argument("--val_seed", type=int, default=0, help="検証のノイズの種(画像 i には val_seed + i)")
    p.add_argument("--rate", type=float, default=0.3, help="ノイズ率")
    p.add_argument("--dict", default="dictionaries/G_12x12x36_proj.npy", help="辞書 (K, h, w)")
    p.add_argument("--lam", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], help="λ の候補")
    p.add_argument("--mu", type=float, nargs="+", default=[3.0, 10.0, 30.0, 100.0], help="μ の候補")
    p.add_argument("--rho", type=float, default=10.0, help="ρ")
    p.add_argument("--n_iter", type=int, default=200, help="反復回数")
    p.add_argument("--device", default=None, help="cuda / cpu(省略時は GPU があれば cuda)")
    p.add_argument("--out", default="results/tune_admm", help="結果の保存先")
    return p.parse_args(argv)


def load_val(args, device):
    """検証用画像(きれいな画像とノイズ画像、(N, 1, H, W))。画像の大きさがそろっている前提"""
    _, val_paths = split_train_val(list_images(args.train_dir), args.n_val, args.split_seed)
    clean = torch.stack([load_gray_uint8(p).float()[None] / 255 for p in val_paths]).to(device)
    noisy = torch.cat([add_salt_and_pepper(clean[i:i + 1], args.rate, seed=args.val_seed + i)[0]
                       for i in range(len(val_paths))])
    return clean, noisy, val_paths


def main(argv=None):
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    clean, noisy, val_paths = load_val(args, device)

    # インパルスフィルタ + 辞書、反射パディング(run_baseline.py・UnfoldedL1L1 と同じ)
    filters = load_dictionary(args.dict).to(device)
    K0, h, w = filters.shape
    delta = torch.zeros(1, h, w, device=device)
    delta[0, h // 2, w // 2] = 1.0
    P = max(h, w)
    s = F.pad(noisy, (P, P, P, P), mode="reflect")
    Dhat = filters_to_fft(torch.cat([delta, filters]), *s.shape[-2:])
    wl1, wgr = [0.0] + [1.0] * K0, [1.0] + [0.0] * K0

    grid = []
    for mu in args.mu:
        for lam in args.lam:
            t0 = time.time()
            _, Dx, _ = admm_l1l1(s, Dhat, lam=lam, rho=args.rho, n_iter=args.n_iter, mu=mu,
                                 wl1=wl1, wgr=wgr, log_every=args.n_iter)
            v = psnr_mean(Dx[..., P:-P, P:-P], clean)
            grid.append({"lam": lam, "mu": mu, "psnr": v})
            print(f"mu={mu:g}  lam={lam:g}  PSNR {v:.3f}  ({time.time() - t0:.0f} 秒)", flush=True)
            best = max(grid, key=lambda g: g["psnr"])
            with open(f"{args.out}/results.json", "w") as f:              # 途中で止まっても残るよう毎回保存
                json.dump({"args": vars(args), "val_paths": [os.path.basename(p) for p in val_paths],
                           "grid": grid, "best": best}, f, indent=2, ensure_ascii=False)
    print(f"最良: lam={best['lam']:g}  mu={best['mu']:g}  PSNR {best['psnr']:.3f}")


if __name__ == "__main__":
    main()
