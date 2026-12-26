"""make_figures.py:小さな偽の評価結果から、図と表がすべてできる"""

import json

import numpy as np
from PIL import Image

from experiments.make_figures import MAIN, LAYERS, main


def _fake_eval(d):
    keys = list(dict.fromkeys(list(MAIN) + list(LAYERS)))
    rates = [0.1, 0.3]
    mean = {s: {str(r): {k: {"psnr": 20 + i + r, "ssim": 0.5 + 0.01 * i, "time": 0.1 * (i + 1)}
                         for i, k in enumerate(keys)} for r in rates} for s in ["Set12", "BSD68"]}
    per = {s: {str(r): [{"image": "01.png", "methods": {k: {"psnr": 25.0} for k in keys}}] for r in rates}
           for s in ["Set12", "BSD68"]}
    res = {"args": {"rates": rates, "rep": "data/Set12/01.png"}, "mean": mean, "per_image": per}
    (d / "images").mkdir(parents=True)
    (d / "results.json").write_text(json.dumps(res))
    img = Image.fromarray((np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8))
    img.save(d / "images" / "clean.png")
    for r in ["10", "30"]:
        img.save(d / "images" / f"noisy_rate{r}.png")
        for k in keys:
            img.save(d / "images" / f"{k}_rate{r}.png")


def test_make_figures(tmp_path):
    _fake_eval(tmp_path / "eval")
    out = tmp_path / "fig"
    main(["--eval", str(tmp_path / "eval"), "--out", str(out), "--img_rates", "0.1", "0.3", "--crop", "8", "8", "32"])
    for f in ["fig_psnr_r30.png", "fig_psnr_r10-50.png", "fig_layers.png", "fig_restore_rate10.png",
              "fig_restore_rate30.png", "table_psnr.png", "table_ssim.png", "tables.md"]:
        assert (out / f).stat().st_size > 0
    md = (out / "tables.md").read_text(encoding="utf-8")
    assert "**" in md and "従来ADMM" in md                          # 最良の太字と手法名
