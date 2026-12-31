import torch
import torch.nn as nn
import torch.nn.functional as F

# sizes
B, T, C = 4, 8, 32                           # batch, time (positions), channels
block_size = T
n_embd = C
n_head, head_size = 4, 8                     # C = n_head * head_size
vocab_size = 65
shape = (B, T)
device = 'cpu'
g = torch.Generator().manual_seed(42)

# tensors
data = [1, 2, 3]
idx = torch.randint(0, vocab_size, (B, T))   # token IDs: (B, T)
x = torch.randn(B, T, C)                     # activations: (B, T, C)
a, b = torch.randn(3, 3), torch.randn(3, 3)  # small matrices for @, cat, stack
mask = torch.tril(torch.ones(T, T))          # causal mask: (T, T)
q = k = v = torch.randn(B, n_head, T, head_size)

# model outputs
logits = torch.randn(B, T, vocab_size)       # scores: (B, T, vocab_size)
targets = torch.randint(0, vocab_size, (B, T))
probs = F.softmax(logits[:, -1, :], dim=-1)  # (B, vocab_size)

# training
model = nn.Linear(C, vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

decay_params = model.weight
nodecay_params = model.bias

text = 'Hello World'