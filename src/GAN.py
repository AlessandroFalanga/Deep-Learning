"""GAN minimale che apprende una distribuzione 1D circa N(4, 1)."""

import torch
from torch import nn

torch.manual_seed(0)
G = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 1))
D = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 1))
g_opt = torch.optim.Adam(G.parameters(), lr=1e-3)
d_opt = torch.optim.Adam(D.parameters(), lr=1e-3)
bce = nn.BCEWithLogitsLoss()

for step in range(1000):
    real = torch.randn(128, 1) + 4
    z = torch.randn(128, 5); fake = G(z)
    d_opt.zero_grad()
    d_loss = bce(D(real), torch.ones_like(real)) + bce(D(fake.detach()), torch.zeros_like(fake))
    d_loss.backward(); d_opt.step()
    
    z = torch.randn(128, 5)
    g_opt.zero_grad(); generated = G(z)
    g_loss = bce(D(generated), torch.ones_like(generated))
    d_loss.backward(); d_opt.step()

with torch.no_grad():
    samples = G(torch.randn(5000, 5))
print("Media/std generati:", samples.mean().item(), samples.std().item())
