"""experiments/evaluate.py(最終評価)のテスト(小さな人工データ)"""

import json

from experiments.evaluate import main as eval_main
from experiments.train_unfolded import main as train_main
from test_train import _setup


def test_untrained_model_equals_admm(tmp_path):
    """学習前のモデル(T = 3)と、3 回で止めた従来 ADMM が同じ値になる(同じノイズ・同じ前処理)。
    あわせて、保存するファイルと代表画像を確かめる"""
    args = _setup(tmp_path)                     # 小さな人工データ、T = 3、辞書 5×5
    train_main(args + ["--max_steps", "1", "--epochs", "0", "--out", str(tmp_path / "tr")])
    d = tmp_path / "train"
    out = tmp_path / "ev"
    eval_main(["--sets", str(d), "--rates", "0.1", "0.5", "--models", str(tmp_path / "tr" / "best.pt"),
               "--dict", args[3], "--max_iter", "3", "--eps_abs", "0", "--eps_rel", "0",   # 判定で止めない
               "--rep", str(d / "2.png"), "--device", "cpu", "--out", str(out)])

    res = json.loads((out / "results.json").read_text())
    for rate in ("0.1", "0.5"):
        rows = res["per_image"]["train"][rate]
        assert len(rows) == 6
        for r in rows:
            a, m = r["methods"]["admm_conv"], r["methods"]["tr"]
            assert abs(a["psnr"] - m["psnr"]) < 1e-3 and abs(a["ssim"] - m["ssim"]) < 1e-4
            assert a["n_iter"] == 3
        mean = res["mean"]["train"][rate]["tr"]["psnr"]
        assert abs(mean - sum(r["methods"]["tr"]["psnr"] for r in rows) / 6) < 1e-9
    assert (out / "summary.md").exists()
    names = sorted(p.name for p in (out / "images").iterdir())
    assert names == ["admm_conv_rate10.png", "admm_conv_rate50.png", "clean.png",
                     "noisy_rate10.png", "noisy_rate50.png", "tr_rate10.png", "tr_rate50.png"]


def test_rejects_duplicate_model_names(tmp_path):
    """フォルダ名が同じモデルを 2 つ渡すとエラーにする(以前は後のモデルで黙って上書きした。コードレビューの指摘)"""
    import pytest
    args = _setup(tmp_path)
    train_main(args + ["--max_steps", "1", "--epochs", "0", "--out", str(tmp_path / "tr")])
    ckpt = str(tmp_path / "tr" / "best.pt")
    with pytest.raises(ValueError, match="tr"):
        eval_main(["--sets", str(tmp_path / "train"), "--models", ckpt, ckpt, "--no_admm",
                   "--device", "cpu", "--out", str(tmp_path / "ev")])
