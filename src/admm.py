import torch


def solve_x(b: torch.Tensor, Dhat: torch.Tensor) -> torch.Tensor:
    """(DᵀD + I) x = b を解く。 b: (B, K, H, W) 実数 → x: (B, K, H, W) 実数"""
    bhat = torch.fft.fft2(b)
    a = Dhat.unsqueeze(0)
    ab = (a * bhat).sum(dim=1,keepdim=True)
    a_norm2 = (a.abs() ** 2).sum(dim=1,keepdim=True)
    correction = (a.conj() * ab) / (1 + a_norm2)
    xhat = bhat - correction
    return torch.fft.ifft2(xhat).real
