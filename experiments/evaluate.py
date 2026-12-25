"""最終評価:テスト画像(Set12・BSD68)で、従来 ADMM(収束まで)と学習済みの深層展開モデルを比べる

    python -m experiments.evaluate --models results/unfolded_T10_r30/best.pt --out results/eval

- ノイズ:画像を名前順に並べ、画像 i に seed = seed + i(評価のノイズは固定。どの手法も同じノイズ画像を使う)
- 指標:PSNR、SSIM、1 枚あたりの処理時間(GPU なら同期してから測る)。表は 1 枚ずつの値の平均
- 従来 ADMM:λ・μ・ρ は固定(既定 2.5・10・10。2026-12-11 決定)、辞書は射影済み G、収束判定で止める
- 深層展開:train_unfolded.py の best.pt を読み込む(GPU で保存したものも CPU で読めるよう map_location="cpu")
- 代表画像(--rep、既定は cameraman = Set12/01.png)だけ、全手法・全ノイズ率の復元画像を保存する
保存するもの(--out):results.json(1 枚ずつの値と平均)、summary.md(平均の表)、images/(代表画像)
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from src.admm import admm_l1l1
from src.data import list_images, load_gray_uint8
from src.noise import add_salt_and_pepper
from src.ops import filters_to_fft
from src.unfolded import UnfoldedL1L1, UnfoldedL2
from src.utils import load_dictionary, psnr, save_image, ssim


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="テスト画像での最終評価")
    p.add_argument("--sets", nargs="+", default=["data/Set12", "data/BSD68"], help="テスト画像のフォルダ")
    p.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7], help="ノイズ率")
    p.add_argument("--seed", type=int, default=0, help="ノイズの種(固定。画像 i には seed + i)")
    p.add_argument("--models", nargs="*", default=[], help="学習済みモデル(best.pt)。名前はフォルダ名")
    # 従来 ADMM
    p.add_argument("--no_admm", action="store_true", help="従来 ADMM を評価しない")
    p.add_argument("--dict", default="dictionaries/G_12x12x36_proj.npy", help="従来 ADMM の辞書 (K, h, w)")
    p.add_argument("--lam", type=float, default=2.5, help="従来 ADMM の λ")
    p.add_argument("--mu", type=float, default=10.0, help="従来 ADMM の μ")
    p.add_argument("--rho", type=float, default=10.0, help="従来 ADMM の ρ")
    p.add_argument("--max_iter", type=int, default=2000, help="従来 ADMM の最大反復回数")
    p.add_argument("--eps_abs", type=float, default=1e-6, help="収束判定の絶対許容誤差")
    p.add_argument("--eps_rel", type=float, default=1e-3, help="収束判定の相対許容誤差")
    # その他
    p.add_argument("--rep", default="data/Set12/01.png", help="復元画像を保存する代表画像(cameraman)")
    p.add_argument("--device", default=None, help="cuda / cpu(省略時は GPU があれば cuda)")
    p.add_argument("--out", default="results/eval", help="結果の保存先")
    return p.parse_args(argv)


def load_model(path, device):
    """train_unfolded.py の best.pt / last.pt から深層展開モデルを作る"""
    ckpt = torch.load(path, weights_only=False, map_location="cpu")
    a, sd = ckpt["args"], ckpt["model"]
    cls = UnfoldedL2 if a.get("data_term", "l1") == "l2" else UnfoldedL1L1      # 古いチェックポイントは l1
    # ρ の下限は state_dict に入らないので args から渡す(ない古いものは 0)。下限 < ρ の確認のため ρ の初期値も渡す
    net = cls(sd["filters"], T=a["T"], rho=a["rho"], per_layer=not a["shared"], pad=a["pad"],
              rho_min=a.get("rho_min", 0.0))
    net.load_state_dict(sd)
    return net.to(device).eval()


class ADMM:
    """従来 ADMM(収束まで)。インパルスフィルタ + 辞書、反射パディング(run_baseline.py と同じ)"""

    def __init__(self, args, device):
        filters = load_dictionary(args.dict).to(device)
        K0, h, w = filters.shape
        delta = torch.zeros(1, h, w, device=device)
        delta[0, h // 2, w // 2] = 1.0
        self.filters = torch.cat([delta, filters])
        self.wl1, self.wgr = [0.0] + [1.0] * K0, [1.0] + [0.0] * K0
        self.P = max(h, w)
        self.args = args
        self.n_iter_run = None                               # 直前の画像で実際に回った反復回数

    def __call__(self, noisy):
        a, P = self.args, self.P
        s = F.pad(noisy, (P, P, P, P), mode="reflect")
        Dhat = filters_to_fft(self.filters, *s.shape[-2:])   # 画像の大きさが違うので毎回作る
        _, Dx, hist = admm_l1l1(s, Dhat, lam=a.lam, rho=a.rho, n_iter=a.max_iter, mu=a.mu,
                                wl1=self.wl1, wgr=self.wgr, eps_abs=a.eps_abs, eps_rel=a.eps_rel,
                                log_every=a.max_iter)
        self.n_iter_run = hist["iter"][-1] + 1
        return Dx[..., P:-P, P:-P]


def timed(f, x, device):
    """f(x) とその処理時間 [秒](GPU は非同期なので、前後で同期してから測る)"""
    if str(device).startswith("cuda"):                 # cuda:0 なども
        torch.cuda.synchronize(device)
    t0 = time.time()
    with torch.no_grad():
        y = f(x)
    if str(device).startswith("cuda"):                 # cuda:0 なども
        torch.cuda.synchronize(device)
    return y, time.time() - t0


def mean_table(per_image):
    """1 枚ずつの記録 → {集合: {ノイズ率: {手法: {psnr, ssim, time}}}} の平均"""
    out = {}
    for set_name, by_rate in per_image.items():
        out[set_name] = {}
        for rate, rows in by_rate.items():
            out[set_name][rate] = {}
            for m in rows[0]["methods"]:
                vals = [r["methods"][m] for r in rows]
                out[set_name][rate][m] = {k: sum(v[k] for v in vals) / len(vals) for k in ("psnr", "ssim", "time")}
    return out


def write_summary(path, mean):
    """平均の表を Markdown で書く(集合ごと。行 = 手法、列 = ノイズ率、値 = PSNR / SSIM)"""
    lines = []
    for set_name, by_rate in mean.items():
        rates = list(by_rate)
        methods = list(by_rate[rates[0]])
        lines += [f"## {set_name}(PSNR [dB] / SSIM、1 枚あたりの時間 [秒])", "",
                  "| 手法 | " + " | ".join(f"{float(r):.0%}" for r in rates) + " |",
                  "|---|" + "---:|" * len(rates)]
        for m in methods:
            cells = [f"{by_rate[r][m]['psnr']:.2f} / {by_rate[r][m]['ssim']:.4f} ({by_rate[r][m]['time']:.2f})"
                     for r in rates]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main(argv=None):
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(f"{args.out}/images", exist_ok=True)

    # 手法(名前 → ノイズ画像を受け取って復元画像を返す関数)
    methods = {}
    if not args.no_admm:
        admm = ADMM(args, device)
        methods["admm_conv"] = admm
    for path in args.models:
        name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        if name in methods:                                # 同じ名前だと黙って上書きされるので止める
            raise ValueError(f"モデル名が重複している: {name} ({path})")
        methods[name] = load_model(path, device)

    rep = os.path.abspath(args.rep)
    per_image = {}
    for folder in args.sets:
        set_name = os.path.basename(os.path.normpath(folder))
        per_image[set_name] = {}
        paths = list_images(folder)
        for rate in args.rates:
            rows = []
            for i, path in enumerate(paths):
                clean = (load_gray_uint8(path).float()[None, None] / 255).to(device)
                noisy, _ = add_salt_and_pepper(clean, rate, seed=args.seed + i)
                is_rep = os.path.abspath(path) == rep
                tag = f"rate{round(rate * 100)}"
                if is_rep:
                    save_image(clean, f"{args.out}/images/clean.png")
                    save_image(noisy, f"{args.out}/images/noisy_{tag}.png")

                row = {"image": os.path.basename(path), "methods": {}}
                for name, f in methods.items():
                    restored, sec = timed(f, noisy, device)
                    row["methods"][name] = {"psnr": psnr(restored, clean), "ssim": ssim(restored, clean),
                                            "time": sec}
                    if f is methods.get("admm_conv"):
                        row["methods"][name]["n_iter"] = admm.n_iter_run
                    if is_rep:
                        save_image(restored, f"{args.out}/images/{name}_{tag}.png")
                rows.append(row)
            per_image[set_name][str(rate)] = rows

            # 平均を表示し、途中で止まっても残るよう毎回保存する
            mean = mean_table(per_image)
            msg = "  ".join(f"{m} {v['psnr']:.2f}/{v['ssim']:.4f}" for m, v in mean[set_name][str(rate)].items())
            print(f"{set_name} {rate:.0%}: {msg}", flush=True)
            with open(f"{args.out}/results.json", "w") as fp:
                json.dump({"args": vars(args), "device": device, "mean": mean, "per_image": per_image},
                          fp, indent=2, ensure_ascii=False)
            write_summary(f"{args.out}/summary.md", mean)


if __name__ == "__main__":
    main()
