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


def test_l2_same_val_as_training(tmp_path):
    """--data_term l2 でも、反復回数 = T なら学習スクリプト(UnfoldedL2)の学習前の検証 PSNR と同じ値になる"""
    args = _setup(tmp_path)
    common = ["--train_dir", args[1], "--dict", args[3], "--n_val", "2", "--device", "cpu", "--data_term", "l2"]
    train_main(args + ["--max_steps", "1", "--rate", "0.3", "--data_term", "l2", "--lam", "0.05", "--mu", "0.3",
                       "--rho", "1", "--alpha", "0.5", "--out", str(tmp_path / "tr")])
    tune_main(common + ["--rate", "0.3", "--lam", "0.05", "--mu", "0.3", "--alpha", "0.5", "1.0",
                        "--n_iter", "3", "--out", str(tmp_path / "tu")])
    tr = json.loads((tmp_path / "tr" / "history.json").read_text())
    tu = json.loads((tmp_path / "tu" / "results.json").read_text())

    v = {g["alpha"]: g["psnr"] for g in tu["grid"]}
    assert len(v) == 2 and tu["args"]["rho"] == 1.0
    assert abs(v[0.5] - tr["val"][0]["psnr"]["0.3"]) < 1e-3
    assert len(tr["val"][0]["alpha"]) == 3                              # 層ごとの α を記録している
