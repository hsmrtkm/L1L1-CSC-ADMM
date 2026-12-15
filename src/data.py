"""学習データの準備(画像の読み込み、検証用の分割、パッチの切り出し、データ拡張)

パッチは DnCNN の PyTorch 版(data_generator.py)と同じく、学習の前に一定の間隔(ストライド)で
全部切り出しておく。データ拡張(反転 × 90 度回転の 8 通り)は、バッチを取り出すたびにランダムにかける。
パッチはメモリを節約するため 0〜255 の整数(uint8)で持つ。
"""

import glob
import os

import torch
from skimage import io, img_as_ubyte
from skimage.color import rgb2gray


def list_images(folder: str) -> list:
    """フォルダ内の画像ファイル(png・jpg・bmp・tif)の名前順のリスト"""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif")
    paths = sorted(p for e in exts for p in glob.glob(os.path.join(folder, e)))
    if not paths:
        raise FileNotFoundError(f"{folder} に画像がない(experiments/download_data.py で取得する)")
    return paths


def load_gray_uint8(path: str) -> torch.Tensor:
    """画像をグレースケールの uint8 (H, W) で読み込む"""
    img = io.imread(path)
    if img.ndim == 3:
        img = img[..., 0] if img.shape[2] == 1 else img_as_ubyte(rgb2gray(img[..., :3]))   # (H, W, 1) はそのまま
    return torch.from_numpy(img_as_ubyte(img))


def split_train_val(paths: list, n_val: int, seed: int = 0):
    """画像のリストを、決まった seed でランダムに学習用と検証用(n_val 枚)に分ける"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(paths), generator=g).tolist()
    val = sorted(paths[i] for i in perm[:n_val])
    train = sorted(paths[i] for i in perm[n_val:])
    return train, val


def extract_patches(img: torch.Tensor, size: int, stride: int) -> torch.Tensor:
    """(H, W) の画像から、左上から stride ずつずらして size×size のパッチを全部切り出す → (N, 1, size, size)

    端の余り(stride で割り切れない部分)は使わない(DnCNN と同じ)。
    """
    p = img.unfold(0, size, stride).unfold(1, size, stride)      # (nH, nW, size, size)
    return p.reshape(-1, 1, size, size)


def make_patches(paths: list, size: int = 64, stride: int = 10) -> torch.Tensor:
    """画像ファイルのリストから全パッチを作る → uint8 (N, 1, size, size)"""
    return torch.cat([extract_patches(load_gray_uint8(p), size, stride) for p in paths])


def augment(x: torch.Tensor, mode: int) -> torch.Tensor:
    """反転 × 90 度回転の 8 通りのうち mode 番目をかける(x の最後の 2 次元が画像)

    mode 0〜3: 反時計回りに 90° × mode 回転、mode 4〜7: 上下反転してから 90° × (mode − 4) 回転
    """
    if mode >= 4:
        x = x.flip(-2)
    return torch.rot90(x, mode % 4, dims=(-2, -1))


def random_augment(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """バッチ (B, 1, h, w) の 1 枚ごとに、8 通りからランダムに選んだ変換をかける"""
    modes = torch.randint(0, 8, (batch.shape[0],), generator=generator).tolist()
    return torch.stack([augment(b, m) for b, m in zip(batch, modes)])
