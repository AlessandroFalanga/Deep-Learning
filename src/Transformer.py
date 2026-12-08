"""Transformer Encoder per classificare sequenze di token."""

import torch
from torch import nn

torch.manual_seed(0)
class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size=100, d_model=32, classes=3, max_len=20):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=64, batch_first=True, activation="gelu")
        slef.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d_model, classes)
     def forward(self, token_ids):
         b, seq_len = token_ids.shape
         positions = torch.arange(seq_len, device = token_ids.device).expand(b, seq_len)
         x = self.token_embedding(token_ids) + self.position_embedding(positions)
         encoded = self.encoder(x)
         pooled = encoded.mean(dim=1)
         return self.head(pooled)


x = torch.randint(0, 100, (16, 20)); y = torch.randint(0, 3, (16,))
model = TransformerClassifier(); opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
opt.zero_grad(); logits = model(x)
loss = nn.CrossEntropyLoss()(logits, y); loss.backward(); opt.step()
print(logits.shape, loss.item())
