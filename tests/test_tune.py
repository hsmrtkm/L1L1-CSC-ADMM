"""experiments/tune_admm.py(従来 ADMM の λ・μ の格子探索)のテスト"""

import json

from experiments.train_unfolded import main as train_main
from experiments.tune_admm import main as tune_main
from test_train import _setup


def test_same_val_as_training(tmp_path):
    """反復回数 = T のとき、学習スクリプトの学習前の検証 PSNR と同じ値になる(同じ検証画像・同じノイズ)"""
    args = _setup(tmp_path)                     # 小さな人工データ、T = 3、辞書 5×5
    common = ["--train_dir", args[1], "--dict", args[3], "--n_val", "2", "--device", "cpu"]
    train_main(args + ["--max_steps", "1", "--rate", "0.3", "--out", str(tmp_path / "tr")])
    tune_main(common + ["--rate", "0.3", "--lam", "2.5", "1.0", "--mu", "10", "--n_iter", "3",
                        "--out", str(tmp_path / "tu")])
    tr = json.loads((tmp_path / "tr" / "history.json").read_text())
    tu = json.loads((tmp_path / "tu" / "results.json").read_text())

    assert tu["val_paths"] == tr["val_paths"]
    v = {(g["lam"], g["mu"]): g["psnr"] for g in tu["grid"]}
    assert abs(v[(2.5, 10.0)] - tr["val"][0]["psnr"]["0.3"]) < 1e-3
    assert tu["best"]["psnr"] == max(v.values()) and len(tu["grid"]) == 2
