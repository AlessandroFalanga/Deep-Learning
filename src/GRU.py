"""GRU sequence-to-one: più semplice della LSTM, senza cell state separato."""

import torch
from torch import nn

class GRUClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(5,16, batch_first=True)
        self.head = nn.Linear(16, 2)
    def forward(self, x):
        _, h_n = self.gru(x)
        return self.head(h_n[-1])
    
x = torch.randn(32, 20, 5); y = (x.sum((1,2)) > 0).Long()
model = GRUClassifier(); loss = nn.CrossEntropyLoss()(model(x), y)
loss.backward(); print(loss.item())
