import torch

from src.noise import add_salt_and_pepper


def test_rate_and_values():
    """壊れた画素の割合がほぼ rate で、値は 0 か 1 になっている"""
    img = torch.full((1, 1, 200, 200), 0.5)
    noisy, mask = add_salt_and_pepper(img, 0.3, seed=0)
    assert abs(mask.float().mean().item() - 0.3) < 0.01
    assert torch.all((noisy[mask] == 0) | (noisy[mask] == 1))
    assert torch.all(noisy[~mask] == 0.5)          # 壊していない画素はそのまま


def test_same_seed_same_noise():
    img = torch.rand(1, 1, 32, 32)
    a, _ = add_salt_and_pepper(img, 0.2, seed=1)
    b, _ = add_salt_and_pepper(img, 0.2, seed=1)
    assert torch.equal(a, b)


def test_input_not_modified():
    img = torch.rand(1, 1, 32, 32)
    before = img.clone()
    add_salt_and_pepper(img, 0.5, seed=0)
    assert torch.equal(img, before)

def test_seed_same_as_generator():
    """seed を渡すのと、同じ seed の generator を渡すのは同じノイズ(今までの評価の結果は変わらない)"""
    img = torch.rand(2, 1, 32, 32)
    a, _ = add_salt_and_pepper(img, 0.3, seed=5)
    b, _ = add_salt_and_pepper(img, 0.3, generator=torch.Generator().manual_seed(5))
    assert torch.equal(a, b)


def test_generator_gives_new_noise_each_call():
    """generator を渡すと、呼ぶたびに違うノイズになる(学習用)"""
    img = torch.rand(1, 1, 32, 32)
    g = torch.Generator().manual_seed(0)
    a, _ = add_salt_and_pepper(img, 0.3, generator=g)
    b, _ = add_salt_and_pepper(img, 0.3, generator=g)
    assert not torch.equal(a, b)


def test_per_image_rate():
    """rate に (B,) のテンソルを渡すと、1 枚ごとのノイズ率になる"""
    img = torch.full((3, 1, 200, 200), 0.5)
    rates = torch.tensor([0.1, 0.3, 0.5])
    noisy, mask = add_salt_and_pepper(img, rates, seed=0)
    for i in range(3):
        assert abs(mask[i].float().mean().item() - rates[i].item()) < 0.01
        salt = (noisy[i] == 1).float().mean().item()
        assert abs(salt - rates[i].item() / 2) < 0.01            # 半分が 1(白)
