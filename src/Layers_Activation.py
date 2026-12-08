"""Input/output layer e attivazioni Tanh, GELU, ReLU."""

import torch
from torch import nn

torch.manual_seed(0)

class ActivationDemo(nn.Module):
   def __init__(self, input_dim=4, hidden_dim=8, output_dim=3):
       super().__init__()
       self.input_layer = nn.Linear(input_dim, hidden_dim)
       self.relu = nn.ReLU()
       self.tanh = nn.Tanh()
       self.gelu = nn.GELU()
       self.output_layer = nn.Linear(hidden_dim, output_dim)


    def forward(self, x, activation="relu"):
        z = self.input_layer(x)
        functions = {"relu": self.relu, "tanh": self.tanh, "gelu": self.gelu}
        h = functions[activation](z)
        return self.output_layer(h) # logits, niente Softmax durante il training

x = torch.randn(5,4) # batch di 5 elementi, 4 feature ciascuno
model = ActivationDemo()
for name in ("relu", "tanh", "gelu"):
    logits = model(x, name)
    probabilities = logits.softmax(dim=1)
    print(name, "logits shape:", logits.shape)
    print(probabilities[0], "somma:", probabilities[0].sum().item())
