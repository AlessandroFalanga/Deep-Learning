"""Confronto didattico: sigmoid profonda tende a produrre gradienti piccoli; ReLU aiuta."""

import torch
from torch import nn

torch.manual_seed(1)

def build(activation):
    layers = []
    for _ in range(20):
        layers += [nn.Linear(32, 32), activation()]
    layers += [nn.Linear(32, 1)]
    return nn.Sequential(*layers)


for activation in (nn.Sigmoid, nn.ReLU):
    model = build(activation)
    x = torch.randn(64, 32); target = torch.randn(64, 1)
    loss = nn.MSELoss()(model(x), target)
    loss.backward()
    first_grad = model[0].weight.grad.norm().item()
    last_grad = model[-1].weight.grad.norm().item()
    print(activation.__name__, "grad primo=", first_grad, "grad ultimo=", last_grad,
          "rapporto=", first_grad/(last_grad+1e-12))
