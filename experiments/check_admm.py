import torch
from src.ops import filters_to_fft
from src.admm import admm_l1l1

torch.manual_seed(0)
Dhat = filters_to_fft(torch.randn(8, 7, 7) * 0.1, 64, 64)
s = torch.rand(1, 1, 64, 64)
x, Dx, hist = admm_l1l1(s, Dhat, lam=0.05, rho=1.0, n_iter=200)

for key, vals in hist.items():
    print(key, [round(v, 4) for v in vals[:3]], "...", round(vals[-1], 4))