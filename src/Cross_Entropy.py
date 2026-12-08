"""Cross-entropy multi-classe: logits + target interi."""

import torch
from torch import nn

torch.manual_seed(0)
logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.4, 0.3]], requires_grad=True)

criterion = nn.CrossEntropyLoss()
loss = criterion(logits, targets)
loss.backward()

print("Loss:", loss.item())
print("Gradienti sui logits:")
print(logits.grad)

# CrossEntropyLoss applica internamente log_softmax + negative log likelihood.
# Non applicare Softmax ai logits prima della loss.




