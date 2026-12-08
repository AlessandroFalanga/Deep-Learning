"""Backpropagation manuale e autograd sullo stesso esempio scalare."""

import torch

x, y = 2.0, 10.0
w, b = 3.0, 1.0

prediction = w*x + b
loss = (prediction-y)**2

# dL/dpred = 2(pred-y); dpred/dw=x; dpred/db=1

dloss_dpred = 2*(prediction-y)
dloss_dw = dloss_dpred*x
dloss_db = dloss_dpred
print("Manuale:", loss, dloss_dw, dloss_db)

wt = torch.tensor(3.0, requires_grad=True)
bt = torch.tensor(1.0, requires_grad=True)

prediction_t = wt*torch.tensor(x) + bt
loss_t = (prediction_t-y)**2
loss_t.backward()
print("Autograd:", loss_t.item(), wt.grad.item(), bt.grad.item())
