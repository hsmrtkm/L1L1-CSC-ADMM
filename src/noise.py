"""実験用のノイズ付加"""

import torch


def add_salt_and_pepper(img: torch.Tensor, rate, seed: int = 0, generator: torch.Generator = None):
    """画素の割合 rate をインパルスノイズに置き換える(半分を 0、半分を 1)。

    img : (B, 1, H, W)、値は 0〜1
    rate: ノイズ率。数値ならバッチ全体で同じ。(B,) のテンソルなら 1 枚ごとに違うノイズ率
    seed: generator を渡さないときの乱数の種(評価用。毎回同じノイズになる)
    generator: CPU の torch.Generator を渡すと、それで乱数を作る(学習用。呼ぶたびに違うノイズになる)
    返り値: ノイズ付き画像 (B, 1, H, W)、壊した画素のマスク (B, 1, H, W) bool
    """
    if torch.is_tensor(rate):
        rate = rate.to(device=img.device, dtype=img.dtype).view(-1, 1, 1, 1)   # 1 枚ごとのノイズ率
        if (rate < 0).any() or (rate > 1).any():
            raise ValueError("rate は 0〜1 で指定する")
    elif not 0.0 <= rate <= 1.0:
        raise ValueError("rate は 0〜1 で指定する")

    if generator is None:
        generator = torch.Generator(device="cpu").manual_seed(seed)   # 毎回同じノイズにする
    r = torch.rand(img.shape, generator=generator).to(img.device)   # CPU で作るので GPU でも同じノイズ

    mask = r < rate                       # 壊す画素
    salt = r < rate / 2                   # そのうち半分を 1(白)、残りを 0(黒)

    noisy = img.clone()
    noisy[mask] = 0.0
    noisy[salt] = 1.0
    return noisy, mask
