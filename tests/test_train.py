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

    ckpt = torch.load(out / "last.pt")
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
