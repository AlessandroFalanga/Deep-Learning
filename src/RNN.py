"""RNN sequence-to-one: classifica una sequenza in 2 classi."""

import torch
from torch import nn

class RNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(5, 16, batch_first=True)
        self.head = nn.Linear(16, 2)
    def forward(self, x):
        output, hidden = self.rnn(x)
        return self.head(hidden[-1])

x = torch.randn(32, 12, 5); y = (x.sum((1,2)) > 0).long()
model = RNNClassifier(); loss = nn.CrossEntropyLoss()(model(x), y)
loss.backward()
print(model(x).shape, loss.item())
