"""学習データの準備(src/data.py)と psnr_mean のテスト"""

import numpy as np
import torch
from skimage import io

from src.data import (augment, extract_patches, list_images, load_gray_uint8, make_patches,
                      random_augment, split_train_val)
from src.utils import psnr, psnr_mean


def test_extract_patches_count_and_content():
    """パッチの枚数が ((H−p)//s + 1)·((W−p)//s + 1) で、中身が元の画像の対応する部分と一致する"""
    img = torch.arange(30 * 23).reshape(30, 23)
    size, stride = 8, 5
    P = extract_patches(img, size, stride)
    nH, nW = (30 - size) // stride + 1, (23 - size) // stride + 1
    assert P.shape == (nH * nW, 1, size, size)
    for k in [0, 1, nW, nH * nW - 1]:                       # 左上から横に並ぶ順
        i, j = divmod(k, nW)
        assert torch.equal(P[k, 0], img[i * stride:i * stride + size, j * stride:j * stride + size])


def test_augment_is_the_8_flips_and_rotations():
    """8 通りがすべて違い、mode 0 は何もしない。どれも画素の並べ替えだけ"""
    x = torch.randn(1, 6, 6)
    outs = [augment(x, m) for m in range(8)]
    assert torch.equal(outs[0], x)
    for a in range(8):
        assert torch.equal(outs[a].flatten().sort().values, x.flatten().sort().values)
        for b in range(a):
            assert not torch.equal(outs[a], outs[b])


def test_random_augment_per_image():
    """バッチの 1 枚ごとに、8 通りのどれかがかかっている"""
    batch = torch.randn(16, 1, 5, 5)
    out = random_augment(batch, torch.Generator().manual_seed(0))
    for x, y in zip(batch, out):
        assert any(torch.equal(y, augment(x, m)) for m in range(8))


def test_split_train_val():
    """検証用が n_val 枚、学習用と重ならず、同じ seed なら同じ分け方"""
    paths = [f"img{i:03d}.png" for i in range(40)]
    tr, va = split_train_val(paths, 5, seed=1)
    assert len(va) == 5 and len(tr) == 35
    assert not set(tr) & set(va) and set(tr) | set(va) == set(paths)
    assert split_train_val(paths, 5, seed=1) == (tr, va)


def test_make_patches_from_files(tmp_path):
    """フォルダの画像を読み込み、uint8 のまま全パッチを作る"""
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 256, (20, 18), dtype=np.uint8) for _ in range(2)]
    for i, im in enumerate(imgs):
        io.imsave(tmp_path / f"{i}.png", im, check_contrast=False)
    paths = list_images(str(tmp_path))
    assert torch.equal(load_gray_uint8(paths[0]), torch.from_numpy(imgs[0]))
    P = make_patches(paths, size=8, stride=4)
    assert P.dtype == torch.uint8
    assert P.shape[0] == 2 * ((20 - 8) // 4 + 1) * ((18 - 8) // 4 + 1)


def test_psnr_mean():
    """1 枚ずつの PSNR の平均になる"""
    ref = torch.rand(3, 1, 16, 16)
    x = (ref + 0.05 * torch.randn(3, 1, 16, 16) * torch.tensor([1.0, 2.0, 4.0])[:, None, None, None]).clamp(0, 1)
    expect = sum(psnr(x[i], ref[i]) for i in range(3)) / 3
    assert abs(psnr_mean(x, ref) - expect) < 1e-9
    assert abs(psnr_mean(x, ref) - psnr(x, ref)) > 1e-3     # バッチ全体の psnr とは違う値


def test_psnr_identical_is_inf():
    """完全に一致すれば PSNR は無限大(以前はゼロ除算でエラー。コードレビューの指摘)"""
    ref = torch.rand(1, 1, 8, 8)
    assert psnr(ref, ref) == float("inf")


def test_load_gray_with_channel_axis(tmp_path, monkeypatch):
    """(H, W, 1) の形で読み込まれる画像も、(H, W) のグレースケールとして扱う(コードレビューの指摘)"""
    import src.data
    import src.utils
    img = np.arange(30, dtype=np.uint8).reshape(5, 6)
    monkeypatch.setattr(src.data.io, "imread", lambda path: img[..., None])
    assert torch.equal(load_gray_uint8("dummy.png"), torch.from_numpy(img))
    out = src.utils.load_gray_image("dummy.png")
    assert out.shape == (1, 1, 5, 6) and torch.allclose(out[0, 0], torch.from_numpy(img).float() / 255)
