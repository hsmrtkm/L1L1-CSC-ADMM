"""学習スクリプト experiments/train_unfolded.py の動作確認(小さな人工データで数ステップだけ回す)"""

import json

import numpy as np
import torch
from skimage import io

from experiments.train_unfolded import main


def _setup(tmp_path):
    """小さな画像 6 枚と小さな辞書を作る"""
    rng = np.random.default_rng(0)
    d = tmp_path / "train"
    d.mkdir()
    for i in range(6):
        yy, xx = np.mgrid[0:40, 0:40]
        im = 128 + 60 * np.sin(xx / (3 + i)) * np.cos(yy / 5) + rng.normal(0, 10, (40, 40))
        io.imsave(d / f"{i}.png", np.clip(im, 0, 255).astype(np.uint8), check_contrast=False)
    np.save(tmp_path / "dict.npy", (0.1 * rng.standard_normal((4, 5, 5))).astype(np.float32))
    return ["--train_dir", str(d), "--dict", str(tmp_path / "dict.npy"), "--n_val", "2",
            "--patch", "16", "--stride", "8", "--T", "3", "--device", "cpu", "--log_every", "2"]


def test_train_runs_and_saves(tmp_path):
    """数ステップ回り、モデル・記録・グラフを保存する。学習後もフィルタは射影されている"""
    out = tmp_path / "out"
    main(_setup(tmp_path) + ["--max_steps", "4", "--rate_range", "0.1", "0.5", "--out", str(out)])

    for name in ["last.pt", "best.pt", "history.json", "curves.png"]:
        assert (out / name).exists(), name
    hist = json.loads((out / "history.json").read_text())
    assert [h["epoch"] for h in hist["val"]] == [0, 1]                  # 学習前と打ち切り時
    assert set(hist["val"][0]["psnr"]) == {"0.1", "0.3", "0.5"}          # (b) の検証は 3 つのノイズ率
    assert len(hist["train"]) == 2 and len(hist["val_paths"]) == 2
    assert len(hist["val"][1]["lam"]) == 3                              # 層ごとの λ

    ckpt = torch.load(out / "last.pt", weights_only=False)
    f = ckpt["model"]["filters"]
    assert f.mean(dim=(1, 2)).abs().max() < 1e-6
    assert f.flatten(1).norm(dim=1).max() < 1 + 1e-6
    assert ckpt["model"]["raw_lam"].shape == (3,)
    assert torch.load(out / "best.pt")["epoch"] in (0, 1)              # best は学習前か最後のどちらか


def test_untrained_equals_admm_val(tmp_path):
    """学習前の検証 PSNR は、同じ条件の従来 ADMM(T 回)と同じ値になる"""
    from src.admm import admm_l1l1
    from src.data import list_images, load_gray_uint8, split_train_val
    from src.noise import add_salt_and_pepper
    from src.ops import filters_to_fft
    from src.utils import psnr
    import torch.nn.functional as F

    args = _setup(tmp_path)
    out = tmp_path / "out"
    main(args + ["--max_steps", "1", "--rate", "0.3", "--out", str(out), "--shared"])
    hist = json.loads((out / "history.json").read_text())

    _, val = split_train_val(list_images(str(tmp_path / "train")), 2, 0)
    filt = torch.from_numpy(np.load(tmp_path / "dict.npy"))
    delta = torch.zeros(1, 5, 5); delta[0, 2, 2] = 1
    vals = []
    for i, p in enumerate(val):
        clean = load_gray_uint8(p).float()[None, None] / 255
        noisy, _ = add_salt_and_pepper(clean, 0.3, seed=i)
        s = F.pad(noisy, (5, 5, 5, 5), mode="reflect")
        Dhat = filters_to_fft(torch.cat([delta, filt]), *s.shape[-2:])
        _, Dx, _ = admm_l1l1(s, Dhat, lam=2.5, rho=10.0, n_iter=3, mu=10.0,
                             wl1=[0.0] + [1.0] * 4, wgr=[1.0] + [0.0] * 4)
        vals.append(psnr(Dx[..., 5:-5, 5:-5], clean))
    assert abs(hist["val"][0]["psnr"]["0.3"] - sum(vals) / len(vals)) < 1e-3


def test_resume_gives_same_result(tmp_path):
    """2 エポック続けて学習 = 1 エポックで止めて --resume で 2 エポック目を学習(モデル・記録とも一致)"""
    args = _setup(tmp_path) + ["--rate_range", "0.1", "0.5"]
    main(args + ["--epochs", "2", "--out", str(tmp_path / "a")])
    main(args + ["--epochs", "1", "--out", str(tmp_path / "b")])
    main(args + ["--epochs", "2", "--out", str(tmp_path / "b"), "--resume"])

    a = torch.load(tmp_path / "a" / "last.pt", weights_only=False)
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=False)
    assert a["epoch"] == b["epoch"] == 2 and a["step"] == b["step"]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    ha = json.loads((tmp_path / "a" / "history.json").read_text())
    hb = json.loads((tmp_path / "b" / "history.json").read_text())
    assert ha["val"] == hb["val"] and ha["train"] == hb["train"]


def test_resume_rejects_changed_args(tmp_path):
    """再開時に学習の条件(例:ノイズ率)を変えるとエラーにする"""
    import pytest
    args = _setup(tmp_path)
    main(args + ["--epochs", "1", "--out", str(tmp_path / "a")])
    with pytest.raises(ValueError, match="rate"):
        main(args + ["--epochs", "2", "--rate", "0.5", "--out", str(tmp_path / "a"), "--resume"])


def test_resume_when_log_interval_does_not_divide_epoch(tmp_path):
    """1 エポックのステップ数(8)が記録の間隔(3)で割り切れないときも、続けて学習 = 再開して学習
    (以前は再開時に途中までの損失の合計を捨てていたので、再開後の最初の記録が小さくなった。コードレビューの指摘)"""
    args = _setup(tmp_path) + ["--log_every", "3"]
    main(args + ["--epochs", "2", "--out", str(tmp_path / "a")])
    main(args + ["--epochs", "1", "--out", str(tmp_path / "b")])
    main(args + ["--epochs", "2", "--out", str(tmp_path / "b"), "--resume"])
    ha = json.loads((tmp_path / "a" / "history.json").read_text())
    hb = json.loads((tmp_path / "b" / "history.json").read_text())
    assert [h["step"] for h in ha["train"]] == [3, 6, 9, 12, 15]
    assert ha["train"] == hb["train"]


L2_ARGS = ["--data_term", "l2", "--lam", "0.05", "--mu", "0.3", "--rho", "1", "--alpha", "0.5"]


def test_train_l2_runs_and_resumes(tmp_path):
    """--data_term l2 で学習でき、再開しても続けて学習したのと同じ結果になる。最後以外の層の α は学習で動く"""
    args = _setup(tmp_path) + L2_ARGS
    main(args + ["--epochs", "2", "--out", str(tmp_path / "a")])
    main(args + ["--epochs", "1", "--out", str(tmp_path / "b")])
    main(args + ["--epochs", "2", "--out", str(tmp_path / "b"), "--resume"])
    a = torch.load(tmp_path / "a" / "last.pt", weights_only=False)
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=False)
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    alpha = json.loads((tmp_path / "a" / "history.json").read_text())["val"]
    assert all(x != y for x, y in zip(alpha[0]["alpha"][:-1], alpha[-1]["alpha"][:-1]))
    assert alpha[0]["alpha"][-1] == alpha[-1]["alpha"][-1]              # 最後の層は勾配 0 で動かない


def test_l2_requires_initial_values(tmp_path):
    """--data_term l2 で λ・μ・ρ・α のどれかを省略するとエラー(L1 用の値で学習が止まるのを防ぐ。コードレビュー H-1)"""
    import pytest
    args = _setup(tmp_path) + ["--data_term", "l2", "--lam", "0.05", "--mu", "0.3", "--rho", "1"]
    with pytest.raises(SystemExit):
        main(args + ["--max_steps", "1", "--out", str(tmp_path / "a")])
    assert not (tmp_path / "a").exists()


def test_resume_rejects_old_l1_ckpt_with_l2(tmp_path):
    """data_term がない古い L1 のチェックポイントを --data_term l2 で再開しようとするとエラー(コードレビュー M-2)"""
    import pytest
    args = _setup(tmp_path)
    out = tmp_path / "old_l1"
    main(args + ["--epochs", "1", "--out", str(out)])
    ckpt = torch.load(out / "last.pt", weights_only=False)
    ckpt["args"].pop("data_term")
    ckpt["args"].pop("alpha")
    torch.save(ckpt, out / "last.pt")
    with pytest.raises(ValueError, match="data_term"):
        main(args + L2_ARGS + ["--epochs", "2", "--out", str(out), "--resume"])
    main(args + ["--epochs", "2", "--out", str(out), "--resume"])        # l1 のままなら古いものでも再開できる


def test_rho_min_saved_loaded_and_checked_on_resume(tmp_path):
    """--rho_min は記録され、評価の load_model で復元され、再開時に変えるとエラー。記録のない古いものは 0 扱い"""
    import pytest
    from experiments.evaluate import load_model
    args = _setup(tmp_path)
    out = tmp_path / "rm"
    main(args + L2_ARGS + ["--rho_min", "0.3", "--epochs", "1", "--out", str(out)])
    ckpt = torch.load(out / "last.pt", weights_only=False)
    assert ckpt["args"]["rho_min"] == 0.3
    net = load_model(str(out / "last.pt"), "cpu")
    assert net.rho_min == 0.3
    with torch.no_grad():
        ref = torch.nn.functional.softplus(ckpt["model"]["raw_rho"]) + 0.3
    assert torch.allclose(torch.stack([net.params_of_layer(k)[2] for k in range(net.T)]), ref)
    with pytest.raises(ValueError, match="rho_min"):
        main(args + L2_ARGS + ["--epochs", "2", "--out", str(out), "--resume"])
    # rho_min を記録していない古い L1 のチェックポイントは、下限なしとして読み込み・再開できる
    out1 = tmp_path / "old"
    main(args + ["--epochs", "1", "--out", str(out1)])
    c1 = torch.load(out1 / "last.pt", weights_only=False)
    c1["args"].pop("rho_min")
    torch.save(c1, out1 / "last.pt")
    assert load_model(str(out1 / "last.pt"), "cpu").rho_min == 0.0
    main(args + ["--epochs", "2", "--out", str(out1), "--resume"])
