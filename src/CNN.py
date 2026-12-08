"""CNN minimale per immagini sintetiche 1x28x28, 10 classi."""

import torch
from torch import nn

torch.manual_seed(0)
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Linear(32*7*7, 10)
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.flatten(1))

X = torch.randn(64, 1, 28, 28); y = torch.randint(0, 10, (64,))
model = CNN(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)

opt.zero_grad(); loss = nn.CrossEntropyLoss()(model(X), y)
loss.backward(); opt.step()
print("Output:", model(X).shape, "loss:", loss.item())


