"""MLP per classificazione binaria su dati tabellari sintetici."""

import torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(1000, 20); y = (X[:, :4].sum(1) > 0).long()
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(30):
    opt.zero_grad(); logits = model(X)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward(); opt.step()
with torch.no_grad(): acc = (model(X).argmax(1) == y).float().mean()
print("Accuracy training:", acc.item())
