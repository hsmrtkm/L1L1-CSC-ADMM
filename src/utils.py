"""画像の読み込み・評価指標・保存などの補助関数"""

import numpy as np
import torch
from skimage import io, img_as_float
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity


def load_gray_image(path: str) -> torch.Tensor:
    """画像を読み込み、グレースケール・0〜1 の (1, 1, H, W) テンソルにする"""
    img = img_as_float(io.imread(path))
    if img.ndim == 3:
        img = img[..., 0] if img.shape[2] == 1 else rgb2gray(img[..., :3])   # (H, W, 1) はそのまま
    return torch.from_numpy(img).float()[None, None]


def load_dictionary(path: str) -> torch.Tensor:
    """.npy で保存した辞書 (K, h, w) を読み込む"""
    return torch.from_numpy(np.load(path)).float()


def psnr(x: torch.Tensor, ref: torch.Tensor) -> float:
    """PSNR [dB](画素値の範囲は 0〜1 とする)"""
    mse = torch.mean((x.clamp(0, 1) - ref) ** 2).item()
    if mse == 0.0:                         # 完全に一致(ゼロ除算を避ける)
        return float("inf")
    return float(10 * np.log10(1.0 / mse))


def psnr_mean(x: torch.Tensor, ref: torch.Tensor) -> float:
    """バッチ (B, 1, H, W) の 1 枚ずつの PSNR [dB] の平均(psnr はバッチ全体の MSE から計算するので値が違う)"""
    return sum(psnr(x[i], ref[i]) for i in range(x.shape[0])) / x.shape[0]


def ssim(x: torch.Tensor, ref: torch.Tensor) -> float:
    """SSIM(1 枚分。scikit-image の実装を使う)"""
    a = x.clamp(0, 1).squeeze().cpu().numpy()
    b = ref.squeeze().cpu().numpy()
    return structural_similarity(a, b, data_range=1.0)


def save_image(x: torch.Tensor, path: str) -> None:
    """(1, 1, H, W) の画像を png で保存する"""
    img = (x.clamp(0, 1).squeeze().cpu().numpy() * 255).round().astype(np.uint8)
    io.imsave(path, img, check_contrast=False)