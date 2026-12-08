"""Autoencoder fully connected: compressione 20 -> 3 -> 20."""

import torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(512, 20)
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(20, 12), nn.ReLU(), nn.Linear(12, 3))
        self.decoder = nn.Sequential(nn.Linear(3, 12), nn.ReLU(), nn.Linear(12, 20))
    def forward(self, x): return self.decoder(self.encoder(x))
    
model = Autoencoder(); opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range (100):
    opt.zero_grad(); reconstruction = model(X)
    loss = nn.MSELoss()(reconstruction, X); loss.backward(); opt.step()
print("Reconstruction loss:", loss.item(), "latent shape:", model.encoder(X).shape)
