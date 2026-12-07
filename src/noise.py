"""実験用のノイズ付加"""

import torch


def add_salt_and_pepper(img: torch.Tensor, rate: float, seed: int = 0):
    """画素の割合 rate をインパルスノイズに置き換える(半分を 0、半分を 1)。

    img : (B, 1, H, W)、値は 0〜1
    返り値: ノイズ付き画像 (B, 1, H, W)、壊した画素のマスク (B, 1, H, W) bool
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate は 0〜1 で指定する")

    g = torch.Generator(device="cpu").manual_seed(seed)   # 毎回同じノイズにする
    r = torch.rand(img.shape, generator=g).to(img.device)

    mask = r < rate                       # 壊す画素
    salt = r < rate / 2                   # そのうち半分を 1(白)、残りを 0(黒)

    noisy = img.clone()
    noisy[mask] = 0.0
    noisy[salt] = 1.0
    return noisy, mask