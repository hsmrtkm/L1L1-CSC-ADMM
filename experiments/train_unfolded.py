"""深層展開ネットワーク UnfoldedL1L1(--data_term l2 なら比較手法の UnfoldedL2)の学習

例(ノイズ率 30% 専用モデル、T = 10):
    python -m experiments.train_unfolded --rate 0.3 --epochs 1 --out results/unfolded_T10_r30
例(ノイズ率 10〜50% のランダムで学習する 1 つのモデル):
    python -m experiments.train_unfolded --rate_range 0.1 0.5 --out results/unfolded_T10_r10-50
例(比較手法の L2 版。初期値は tune_admm.py --data_term l2 で決めた値を必ず渡す):
    python -m experiments.train_unfolded --data_term l2 --lam 0.05 --mu 0.3 --rho 1 --rho_min 0.3 --alpha 0.5 --out results/unfolded_l2_T10_r30

流れ:
    1. Train400 を学習用と検証用(--n_val 枚)に分け、学習用から 64×64 のパッチをストライド 10 で全部切り出す
    2. 1 エポック = 全パッチをシャッフルして 1 周。バッチごとにデータ拡張とノイズ付加(毎回新しいノイズ)
    3. 損失 = MSE(出力, きれいなパッチ)。Adam で更新した後、フィルタを射影(平均 0、ノルム ≤ 1)
    4. 学習前と各エポックの終わりに、検証用画像の全体で PSNR を計算(ノイズの seed は固定)
保存するもの(--out):
    last.pt / best.pt  最後のモデル / 検証 PSNR が一番よかったモデル
                       (last.pt には再開用に Adam と乱数の状態も入れる)
    history.json       損失・検証 PSNR・層ごとの λ, μ, ρ の推移
    curves.png         損失と検証 PSNR のグラフ
再開(Colab の接続が切れたとき):同じ引数に --resume を付けて実行すると、last.pt のエポックの次から続ける。
    GPU で保存したものを CPU で再開してもよい(逆も)。
    途中まで進んでいたエポックはやり直しになる。変えてよいのは --epochs・--device・--out など(check_same_args)。
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.data import list_images, load_gray_uint8, make_patches, random_augment, split_train_val
from src.noise import add_salt_and_pepper
from src.unfolded import UnfoldedL1L1, UnfoldedL2
from src.utils import load_dictionary, psnr


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="深層展開ネットワークの学習")
    # データ
    p.add_argument("--train_dir", default="data/Train400", help="学習用画像のフォルダ")
    p.add_argument("--n_val", type=int, default=10, help="学習に使わず検証に回す枚数")
    p.add_argument("--split_seed", type=int, default=0, help="学習用・検証用に分ける乱数の種")
    p.add_argument("--patch", type=int, default=64, help="パッチの大きさ")
    p.add_argument("--stride", type=int, default=10, help="パッチを切り出す間隔(DnCNN の PyTorch 版と同じ 10)")
    p.add_argument("--no_aug", action="store_true", help="データ拡張(反転 × 90 度回転)をしない")
    # ノイズ
    p.add_argument("--rate", type=float, default=0.3, help="学習のノイズ率((a) 専用モデル)")
    p.add_argument("--rate_range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                   help="指定すると、ノイズ率を 1 枚ごとに MIN〜MAX の一様乱数にする((b)。--rate は無視)")
    p.add_argument("--val_rates", type=float, nargs="+", default=None,
                   help="検証のノイズ率(省略時は (a) なら --rate、(b) なら 0.1 0.3 0.5)")
    p.add_argument("--val_seed", type=int, default=0, help="検証のノイズの種(固定。画像 i には val_seed + i)")
    # モデル
    p.add_argument("--dict", default="dictionaries/G_12x12x36_proj.npy", help="辞書の初期値 (K, h, w)")
    p.add_argument("--data_term", choices=["l1", "l2"], default="l1",
                   help="l1: 提案手法(L1-L1)、l2: 比較手法(L2 データ項 + ノイズ用インパルスフィルタ)")
    p.add_argument("--T", type=int, default=10, help="層数")
    p.add_argument("--shared", action="store_true", help="λ・μ・ρ(l2 では α も)を全層で共有する(省略時は層ごと)")
    p.add_argument("--lam", type=float, default=None, help="λ の初期値(l1 の省略時 2.5。l2 では必ず指定)")
    p.add_argument("--mu", type=float, default=None, help="μ の初期値(l1 の省略時 10。l2 では必ず指定)")
    p.add_argument("--rho", type=float, default=None, help="ρ の初期値(l1 の省略時 10。l2 では必ず指定)")
    p.add_argument("--rho_min", type=float, default=0.0,
                   help="ρ の下限(学習中も ρ > rho_min に保つ)。0 なら下限なし。L2 版は ρ が小さくなりすぎて大きな画像で崩れたので付ける")
    p.add_argument("--alpha", type=float, default=None, help="ノイズ用マップの重み α の初期値(l2 では必ず指定。l1 では使わない)")
    p.add_argument("--pad", type=int, default=None, help="反射パディングの幅(省略時はフィルタの大きさ = 12)")
    # 学習
    p.add_argument("--epochs", type=int, default=5, help="エポック数(まず 5 で検証 PSNR の伸びを見る。2026-12-11 決定)")
    p.add_argument("--resume", action="store_true", help="--out の last.pt から再開する")
    p.add_argument("--max_steps", type=int, default=None, help="この回数で打ち切る(動作確認用)")
    p.add_argument("--batch", type=int, default=8, help="バッチの大きさ")
    p.add_argument("--lr_scalar", type=float, default=1e-2, help="λ・μ・ρ(l2 では α も)の学習率")
    p.add_argument("--lr_filter", type=float, default=1e-4, help="フィルタの学習率")
    p.add_argument("--seed", type=int, default=0, help="学習の乱数の種(シャッフル・拡張・ノイズ)")
    p.add_argument("--log_every", type=int, default=100, help="損失を表示・記録する間隔(ステップ)")
    p.add_argument("--device", default=None, help="cuda / cpu(省略時は GPU があれば cuda)")
    p.add_argument("--out", default="results/unfolded", help="結果の保存先")
    args = p.parse_args(argv)
    if args.data_term == "l2":
        # L1 用の値のままだとしきい値が大きすぎて λ・α の勾配が 0 になるので、既定値は置かない(格子探索で決めた値を渡す)
        missing = [f"--{k}" for k in ["lam", "mu", "rho", "alpha"] if getattr(args, k) is None]
        if missing:
            p.error("--data_term l2 では " + " ".join(missing) + " を指定する(tune_admm.py --data_term l2 で決めた値)")
    else:
        args.lam = 2.5 if args.lam is None else args.lam
        args.mu = 10.0 if args.mu is None else args.mu
        args.rho = 10.0 if args.rho is None else args.rho
        args.alpha = None                                                 # l1 では使わないので記録しない
    return args


def layer_params(net):
    """層ごとの λ, μ, ρ の値(記録用)"""
    vals = [[v.item() for v in net.params_of_layer(k)] for k in range(net.T)]
    out = {name: [v[i] for v in vals] for i, name in enumerate(["lam", "mu", "rho"])}
    if isinstance(net, UnfoldedL2):
        out["alpha"] = [net.alpha_of_layer(k).item() for k in range(net.T)]
    return out


@torch.no_grad()
def validate(net, images, rates, seed, device):
    """検証用画像の全体で PSNR を計算し、ノイズ率ごとの平均を返す(ノイズは画像 i に seed + i で固定)"""
    out = {}
    for rate in rates:
        vals = []
        for i, img in enumerate(images):
            clean = img.to(device).float()[None, None] / 255
            noisy, _ = add_salt_and_pepper(clean, rate, seed=seed + i)
            vals.append(psnr(net(noisy), clean))
        out[str(rate)] = sum(vals) / len(vals)
    return out


def main(argv=None):
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    val_rates = args.val_rates or ([0.1, 0.3, 0.5] if args.rate_range else [args.rate])

    # 1. データ
    train_paths, val_paths = split_train_val(list_images(args.train_dir), args.n_val, args.split_seed)
    patches = make_patches(train_paths, args.patch, args.stride)          # uint8 (N, 1, p, p)、CPU に置く
    val_images = [load_gray_uint8(p) for p in val_paths]
    n_batches = patches.shape[0] // args.batch                            # 端数のバッチは使わない
    print(f"学習 {len(train_paths)} 枚 → パッチ {patches.shape[0]} 枚(1 エポック {n_batches} ステップ)、"
          f"検証 {len(val_paths)} 枚、device={device}")

    # 2. モデルと最適化手法(学習率はスカラーとフィルタで分ける)
    if args.data_term == "l2":
        net = UnfoldedL2(load_dictionary(args.dict), T=args.T, lam=args.lam, mu=args.mu, rho=args.rho,
                         alpha=args.alpha, per_layer=not args.shared, pad=args.pad, rho_min=args.rho_min).to(device)
        scalars = [net.raw_lam, net.raw_mu, net.raw_rho, net.raw_alpha]
    else:
        net = UnfoldedL1L1(load_dictionary(args.dict), T=args.T, lam=args.lam, mu=args.mu, rho=args.rho,
                           per_layer=not args.shared, pad=args.pad, rho_min=args.rho_min).to(device)
        scalars = [net.raw_lam, net.raw_mu, net.raw_rho]
    opt = torch.optim.Adam([
        {"params": scalars, "lr": args.lr_scalar},
        {"params": [net.filters], "lr": args.lr_filter},
    ])
    g = torch.Generator().manual_seed(args.seed)                          # 学習の乱数(CPU)

    if args.resume:
        # 3'. 再開:モデル・Adam・乱数・記録を last.pt から戻す
        # GPU で保存したものを CPU でも読めるよう、いったん CPU に読み込む(モデルと Adam は後で net のデバイスへ移る)
        ckpt = torch.load(f"{args.out}/last.pt", weights_only=False, map_location="cpu")
        check_same_args(ckpt["args"], vars(args))
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        g.set_state(ckpt["rng"])
        hist, best, step = ckpt["hist"], ckpt["best"], ckpt["step"]
        run_loss = ckpt.get("run_loss", 0.0)                              # 記録の間隔の途中までの損失の合計
        start = ckpt["epoch"] + 1
        print(f"epoch {ckpt['epoch']} の終わりから再開")
    else:
        # 3. 学習前(= T 回で止めた従来 ADMM)の検証
        hist = {"args": vars(args), "val_paths": [os.path.basename(p) for p in val_paths],
                "train": [], "val": [], "time_sec": 0.0}
        val = validate(net, val_images, val_rates, args.val_seed, device)
        hist["val"].append({"epoch": 0, "step": 0, "psnr": val, **layer_params(net)})
        print(f"epoch 0  検証 PSNR {val}")
        best, step, start, run_loss = sum(val.values()) / len(val), 0, 1, 0.0
        torch.save({"model": net.state_dict(), "args": vars(args), "epoch": 0, "val": val}, f"{args.out}/best.pt")

    # 4. 学習
    t0, step0, time0 = time.time(), step, hist["time_sec"]
    done = False
    for epoch in range(start, args.epochs + 1):
        perm = torch.randperm(patches.shape[0], generator=g)
        for b in range(n_batches):
            clean = patches[perm[b * args.batch:(b + 1) * args.batch]]
            if not args.no_aug:
                clean = random_augment(clean, g)
            clean = clean.to(device).float() / 255
            if args.rate_range:
                lo, hi = args.rate_range
                rate = lo + (hi - lo) * torch.rand(clean.shape[0], generator=g)   # 1 枚ごとのノイズ率
            else:
                rate = args.rate
            noisy, _ = add_salt_and_pepper(clean, rate, generator=g)

            loss = F.mse_loss(net(noisy), clean)
            opt.zero_grad()
            loss.backward()
            opt.step()
            net.project_()                                                # 平均 0、ノルム ≤ 1 に戻す

            step += 1
            run_loss += loss.item()
            if step % args.log_every == 0:
                sec = (time.time() - t0) / (step - step0)
                hist["train"].append({"epoch": epoch, "step": step, "loss": run_loss / args.log_every})
                print(f"epoch {epoch}  step {step}  loss {run_loss / args.log_every:.3e}  ({sec:.3f} 秒/ステップ)")
                run_loss = 0.0
            if args.max_steps and step >= args.max_steps:
                done = True
                break

        # 5. エポックの終わり(または打ち切り)に検証して保存
        val = validate(net, val_images, val_rates, args.val_seed, device)
        hist["val"].append({"epoch": epoch, "step": step, "psnr": val, **layer_params(net)})
        hist["time_sec"] = time0 + time.time() - t0
        print(f"epoch {epoch}  検証 PSNR {val}")
        ckpt = {"model": net.state_dict(), "args": vars(args), "epoch": epoch, "val": val}
        if sum(val.values()) / len(val) > best:
            best = sum(val.values()) / len(val)
            torch.save(ckpt, f"{args.out}/best.pt")
        # last.pt には再開用の状態も入れる
        torch.save({**ckpt, "opt": opt.state_dict(), "rng": g.get_state(), "hist": hist,
                    "best": best, "step": step, "run_loss": run_loss}, f"{args.out}/last.pt")
        with open(f"{args.out}/history.json", "w") as f:
            json.dump(hist, f, indent=2, ensure_ascii=False)
        save_curves(hist, f"{args.out}/curves.png")
        if done:
            break


def check_same_args(old, new):
    """再開するときに、学習の条件が保存したときと同じか確かめる(変えてよいのは下の引数だけ)

    data_term・alpha がない古いチェックポイント(L2 版を足す前)は l1 として扱う。
    rho_min がない古いチェックポイントは下限なし(0)として扱う。
    """
    old_dt, new_dt = old.get("data_term", "l1"), new.get("data_term", "l1")
    if old_dt != new_dt:
        raise ValueError(f"保存したときと引数が違う: data_term={old_dt}→{new_dt}")
    old_rm, new_rm = old.get("rho_min", 0.0), new.get("rho_min", 0.0)
    if old_rm != new_rm:
        raise ValueError(f"保存したときと引数が違う: rho_min={old_rm}→{new_rm}")
    free = {"epochs", "resume", "device", "max_steps", "log_every", "out"}
    diff = [k for k in old if k not in free and old[k] != new.get(k)]
    if diff:
        raise ValueError("保存したときと引数が違う: " + ", ".join(f"{k}={old[k]}→{new.get(k)}" for k in diff))


def save_curves(hist, path):
    """損失と検証 PSNR のグラフ"""
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    if hist["train"]:
        ax[0].semilogy([h["step"] for h in hist["train"]], [h["loss"] for h in hist["train"]])
    ax[0].set_title("train loss (MSE)")
    ax[0].set_xlabel("step")
    for rate in hist["val"][0]["psnr"]:
        ax[1].plot([h["step"] for h in hist["val"]], [h["psnr"][rate] for h in hist["val"]], "o-",
                   label=f"rate {rate}")
    ax[1].set_title("validation PSNR [dB]")
    ax[1].set_xlabel("step")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
