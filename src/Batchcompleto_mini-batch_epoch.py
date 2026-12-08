"""Batch completo, mini-batch ed epoch con DataLoader."""

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(0)
X = torch.randn(1000, 10)
y = (X[:, 0] + X[:, 1] > 0).long()
dataset = TensorDataset(X,y)

# Full-batch: batch_size=len(dataset). Mini-batch: es. 32.
loader = DataLoader(dataset, batch_size=32, shuffle=True)
model = nn.Linear(10, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
criterion = nn.CrossEntropyLoss()

for epoch in range(5):
    total_loss = 0.0
    for xb, yb in loader:  # una iterazione = un mini-batch
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(xb)
     print(f"epoch={epoch+1}, loss_media={total_loss/len(dataset):.4f}")

