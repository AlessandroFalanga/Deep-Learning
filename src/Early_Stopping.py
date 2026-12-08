"""Early stopping su validation loss, con salvataggio in memoria dei pesi migliori."""

import copy, torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(600, 8); y = (X[:, :2].sum(1) > 0).long()
X_train, X_val = X[:500], X[500:]
y_train, y_val = y[:500], y[500:]
model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 2))
opt = torch.optim.Adam(model.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()
patience, bad_epochs = 5, 0
best_loss, best_state = float('inf'), None

for epoch in range (100)
    model.train(); opt.zero_grad()
    train_loss = loss_fn(model(X_train, y_train)
    train_loss.backward(); opt.step()
    
    
    model.eval()
    with torch.no_grad(): val_loss = loss_fn(model(X_val), y_val).item()
    if val_loss < best_loss - 1e-4:
        best_loss, bad_epochs = val_loss, 0
        best_state = copy.deepcopy(model.state_dict())
    else:
        bad_epochs += 1
    print(epoch, round(train_loss.item(), 4), round(val_loss, 4), bad_epochs)
    if bad_epochs >= patience:
        print("Early stopping")
        break

model.load_state_dict(best_state)
