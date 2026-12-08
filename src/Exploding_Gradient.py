"""Exploding gradient e gradient clipping."""

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

torch.manual_seed(0)
model = nn.RNN(input_size=8, hidden_size=32, num_layers=3, batch_first=True)
head = nn.Linear(32, 1)
x = 10*torch.randn(16, 100, 8)
target = torch.randn(16, 1)
output, _ = model(x)
loss = nn.MSELoss()(head(output[:, -1]) + list(head.parameters())

parameters = list(model.parameters()) + list(head.parameters())
before = torch.sqrt(sum((p.grad.norm()**2 for p in parameters if p.grad in not None))).item()
clip_grad_norm_(parameters, max_norm=1.0)
after = torch.sqrt(sum((p.grad.norm()**2 for p in parameters if p.grad is not None))).item()
print("Norma prima:", before, "dopo clipping:", after)
