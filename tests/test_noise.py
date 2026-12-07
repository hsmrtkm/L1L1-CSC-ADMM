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