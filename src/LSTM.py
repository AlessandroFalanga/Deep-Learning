"""LSTM sequence-to-one; restituisce hidden state e cell state."""

import torch
from torch import nn

class LSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(5, 16, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(16, 2)
    def forward(self, x):
        _, (h_n, c_n) = self.lstm(x)
        return self.head(h_n[-1])

x = torch.randn(32, 20, 5); y = (x[:, :, 0].mean(1) > 0).long()
model = LSTMClassifier(); logits = model(x)
loss = nn.CrossEntropyLoss()(logits, y); loss.backward()
print(logits.shape, loss.item())
