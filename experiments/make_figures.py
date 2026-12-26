"""発表用の比較表と図を作る(evaluate.py の結果から)

例:
    python -m experiments.make_figures --eval results/eval_l2 --out results/figures

作るもの(--out):
    fig_psnr_r30.png     : ノイズ率と PSNR(Set12・BSD68)。30% で学習した L1 版・L2 版と従来 ADMM
    fig_psnr_r10-50.png  : 同じく、10〜50% で学習した L1 版・L2 版と従来 ADMM
    fig_layers.png       : L1 版の層数(T = 5・10・20)と全層共有の比較(Set12)
    fig_restore_rateXX.png: 代表画像(cameraman)の復元画像と拡大図(ノイズ率ごと)
    table_psnr.png / table_ssim.png: 平均 PSNR・SSIM の表(列ごとの最良を太字)
    tables.md            : 同じ表の Markdown 版(スライドに打ち込むとき用)
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib import font_manager                 # noqa: E402
from matplotlib.patches import Rectangle            # noqa: E402
from PIL import Image                               # noqa: E402

# --- 表示名と色(色は「何の手法か」で固定。図が変わっても同じ手法は同じ色) ---
GRAY, BLUE, ORANGE = "#666666", "#257de0", "#f47230"     # 従来 ADMM・L1 版・L2 版
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MAIN = {   # 結果のキー: (表示名, 色, 線の種類, 印)
    "admm_conv": ("従来ADMM(収束まで)", GRAY, "-", "D"),
    "unfolded_T10_r30": ("L1深層展開・提案(30%で学習)", BLUE, "-", "o"),
    "unfolded_T10_r10-50": ("L1深層展開・提案(10〜50%で学習)", BLUE, "--", "o"),
    "unfolded_l2_T10_r30_rmin1": ("L2深層展開(30%で学習)", ORANGE, "-", "s"),
    "unfolded_l2_T10_r10-50_rmin1": ("L2深層展開(10〜50%で学習)", ORANGE, "--", "s"),
}
LAYERS = {  # 層数は順序のある量なので、同じ青の濃淡(薄い = 層が少ない)
    "admm_conv": ("従来ADMM(収束まで)", GRAY, "-", "D"),
    "unfolded_T5_r30": ("T = 5", "#84b9f3", "-", "o"),
    "unfolded_T10_r30": ("T = 10", BLUE, "-", "o"),
    "unfolded_T20_r30": ("T = 20", "#0f4a96", "-", "o"),
    "unfolded_T10_r30_shared": ("T = 10・全層共有", BLUE, ":", "s"),
}
# 折れ線は線が多いと読めないので、学習のノイズ率ごとに図を分ける(各図 3 本)
PSNR_FIGS = {
    "fig_psnr_r30.png": ["admm_conv", "unfolded_T10_r30", "unfolded_l2_T10_r30_rmin1"],
    "fig_psnr_r10-50.png": ["admm_conv", "unfolded_T10_r10-50", "unfolded_l2_T10_r10-50_rmin1"],
}
RESTORE = ["admm_conv", "unfolded_T10_r10-50", "unfolded_l2_T10_r10-50_rmin1"]   # 復元画像を並べる手法


def setup_font():
    """日本語が表示できるフォントを使う(Noto Sans CJK JP があれば)"""
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams.update({"axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200})


def rate_key(r):
    """results.json のノイズ率のキー('0.1' など)"""
    return str(float(r))


def plot_rate(ax, mean, rates, methods, title):
    """1 つのデータセットの「ノイズ率 → PSNR」の折れ線"""
    for key, (label, color, ls, mk) in methods.items():
        if key not in mean[rate_key(rates[0])]:
            continue
        y = [mean[rate_key(r)][key]["psnr"] for r in rates]
        ax.plot([r * 100 for r in rates], y, ls, color=color, marker=mk, markersize=7, linewidth=2,
                label=label, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("ノイズ率 [%]")
    ax.set_xticks([r * 100 for r in rates])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_by_rate(res, methods, sets, path, ncol):
    """データセットごとに横に並べた折れ線(y 軸はそろえる)+ 下に凡例"""
    rates = [float(r) for r in res["args"]["rates"]]
    fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 4.4), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], sets):
        plot_rate(ax, res["mean"][s], rates, methods, s)
    axes[0][0].set_ylabel("PSNR [dB]")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=ncol, frameon=False, fontsize=10, handlelength=3.5)
    fig.tight_layout(rect=(0, 0.06 + 0.05 * ((len(h) - 1) // ncol), 1, 1))
    fig.savefig(path)
    plt.close(fig)


def rep_psnr(res, key, rate):
    """代表画像の PSNR(results.json の 1 枚ごとの値から)"""
    rep = res["args"]["rep"]
    s, name = os.path.basename(os.path.dirname(rep)), os.path.basename(rep)
    for item in res["per_image"][s][rate_key(rate)]:
        if item["image"] == name:
            return item["methods"][key]["psnr"]
    return None


def fig_restore(res, eval_dir, rate, methods, crop, path):
    """代表画像:原画像・ノイズ画像・各手法の復元画像(上段)と、その拡大図(下段)"""
    img_dir = os.path.join(eval_dir, "images")
    tag = f"rate{round(rate * 100)}"
    cols = [("原画像", "clean.png", None), (f"ノイズ画像({round(rate * 100)}%)", f"noisy_{tag}.png", None)]
    cols += [(MAIN.get(k, (k,))[0], f"{k}_{tag}.png", k) for k in methods]
    y, x, size = crop
    fig, axes = plt.subplots(2, len(cols), figsize=(2.6 * len(cols), 5.9), squeeze=False)
    for j, (label, fname, key) in enumerate(cols):
        im = Image.open(os.path.join(img_dir, fname)).convert("L")
        top, bot = axes[0][j], axes[1][j]
        top.imshow(im, cmap="gray", vmin=0, vmax=255)
        top.add_patch(Rectangle((x, y), size, size, fill=False, edgecolor="#ec4647", linewidth=1.5))
        bot.imshow(im.crop((x, y, x + size, y + size)), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        head = label.replace("(", "\n(") if key else label
        if key:
            p = rep_psnr(res, key, rate)
            head += f"\n{p:.2f} dB" if p is not None else ""
        top.set_title(head, fontsize=9.5)
        for a in (top, bot):
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def table_rows(res, methods, sets, metric):
    """表の中身:各行 = 手法、各列 = (データセット, ノイズ率)"""
    rates = [float(r) for r in res["args"]["rates"]]
    cols = [(s, r) for s in sets for r in rates]
    rows = []
    for key, (label, *_rest) in methods.items():
        if key not in res["mean"][sets[0]][rate_key(rates[0])]:
            continue
        rows.append((label, [res["mean"][s][rate_key(r)][key][metric] for s, r in cols]))
    best = [max(row[1][c] for row in rows) for c in range(len(cols))]
    return cols, rows, best


def save_table_png(res, methods, sets, metric, path):
    """平均値の表を画像にする(列ごとの最良を太字)。時間の列は BSD68(なければ最後のデータセット)の全ノイズ率の平均"""
    cols, rows, best = table_rows(res, methods, sets, metric)
    fmt = "{:.2f}" if metric == "psnr" else "{:.4f}"
    ts = "BSD68" if "BSD68" in sets else sets[-1]
    rates = [float(r) for r in res["args"]["rates"]]
    keys = [k for k in methods if k in res["mean"][sets[0]][rate_key(rates[0])]]
    times = [sum(res["mean"][ts][rate_key(r)][k]["time"] for r in rates) / len(rates) for k in keys]
    header = ["手法"] + [f"{s}\n{round(r * 100)}%" for s, r in cols] + [f"時間 [s]\n({ts})"]
    cells = [[lab] + [fmt.format(v) for v in vals] + [f"{t:.2f}"] for (lab, vals), t in zip(rows, times)]
    fig, ax = plt.subplots(figsize=(1.05 * len(header) + 2.6, 0.5 * (len(cells) + 1) + 0.4))
    ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=header, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 2.0)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if i == 0:
            cell.set_facecolor("#f4f4f4")
            cell.set_text_props(fontweight="bold")
        elif 1 <= j <= len(cols) and rows[i - 1][1][j - 1] == best[j - 1]:
            cell.set_text_props(fontweight="bold")
        if j == 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"
    tb.auto_set_column_width(0)
    title = "平均 PSNR [dB]" if metric == "psnr" else "平均 SSIM"
    ax.set_title(f"{title}(太字は各列の最良)", fontsize=12, pad=6)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def tables_md(res, sets):
    """PSNR・SSIM の表を Markdown で(最良は太字)"""
    out = []
    for metric, title, fmt in [("psnr", "平均 PSNR [dB]", "{:.2f}"), ("ssim", "平均 SSIM", "{:.4f}")]:
        for methods, name in [(MAIN, "主な比較"), (LAYERS, "L1 版の層数と全層共有(30%で学習)")]:
            cols, rows, best = table_rows(res, methods, sets, metric)
            out.append(f"### {title}:{name}\n")
            out.append("| 手法 | " + " | ".join(f"{s} {round(r * 100)}%" for s, r in cols) + " |")
            out.append("|---|" + "---:|" * len(cols))
            for label, vals in rows:
                cells = [f"**{fmt.format(v)}**" if v == b else fmt.format(v) for v, b in zip(vals, best)]
                out.append(f"| {label} | " + " | ".join(cells) + " |")
            out.append("")
    return "\n".join(out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="発表用の比較表と図")
    p.add_argument("--eval", default="results/eval_l2", help="evaluate.py の結果のフォルダ(results.json と images/)")
    p.add_argument("--sets", nargs="+", default=["Set12", "BSD68"], help="図と表に使うデータセット")
    p.add_argument("--img_rates", type=float, nargs="+", default=[0.1, 0.3, 0.5], help="復元画像の図を作るノイズ率")
    p.add_argument("--crop", type=int, nargs=3, default=[40, 120, 90], metavar=("Y", "X", "SIZE"),
                   help="拡大する範囲(左上の行・列と一辺の画素数)")
    p.add_argument("--out", default="results/figures", help="保存先")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    setup_font()
    with open(os.path.join(args.eval, "results.json"), encoding="utf-8") as f:
        res = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    for fname, keys in PSNR_FIGS.items():
        fig_by_rate(res, {k: MAIN[k] for k in keys}, args.sets, os.path.join(args.out, fname), ncol=3)
    fig_by_rate(res, LAYERS, args.sets[:1], os.path.join(args.out, "fig_layers.png"), ncol=2)
    methods = [k for k in RESTORE if k in res["mean"][args.sets[0]][rate_key(args.img_rates[0])]]
    for r in args.img_rates:
        fig_restore(res, args.eval, r, methods, args.crop, os.path.join(args.out, f"fig_restore_rate{round(r * 100)}.png"))
    save_table_png(res, MAIN, args.sets, "psnr", os.path.join(args.out, "table_psnr.png"))
    save_table_png(res, MAIN, args.sets, "ssim", os.path.join(args.out, "table_ssim.png"))
    with open(os.path.join(args.out, "tables.md"), "w", encoding="utf-8") as f:
        f.write(tables_md(res, args.sets))
    print(f"保存しました: {args.out}")


if __name__ == "__main__":
    main()
