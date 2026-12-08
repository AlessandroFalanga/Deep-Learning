"""Gradient descent usato direttamente, senza torch.optim."""
import torch

torch.manual_seed(0)
x = torch.linspace(-2, 2, 100).unsqueeze(1)
y = 3*x + 2 + 0.1*torch.randn_like(x)
w = torch.randn(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
learning_rate = 0.05

for step in range(201):
    prediction = x*w + b
    loss = ((prediction - y)**2).mean()
    loss.backward()
    with torch.no_grad():
        w -= learning_rate*w.grad
        b -= learning_rate*b.grad
    w.grad.zero_(); b.grad.zero_()
    if step % 50 == 0:
        print(step, loss.item(), "w", w.item(), "b=", b.item())
