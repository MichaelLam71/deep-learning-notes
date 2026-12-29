import torch
import torch.nn.functional as F

# placeholders, used all through the notes
B, T, C = 4, 8, 32                       # batch, time (positions), channels
vocab_size = 65
shape = (B, T)
data = [1, 2, 3]
idx = torch.randint(0, vocab_size, (B, T))   # token IDs: (B, T)
x = torch.randn(B, T, C)                 # activations: (B, T, C)
g = torch.Generator().manual_seed(42)

# MAKING TENSORS
torch.tensor(data, dtype=torch.float32)          # from a list, scalar, tuple or numpy array
torch.zeros(shape, dtype=torch.float32)          # shape of 0s
torch.ones(shape)                                # shape of 1s
torch.randn(shape, generator=g)                  # shape, from a normal distribution (mean 0, std 1)
torch.randint(0, vocab_size, shape, generator=g) # shape of whole numbers from low to high - 1
torch.arange(T)                                  # [0, 1, ..., T-1]; also (start, end, step), end not included
torch.linspace(0, 1, steps=5)                    # 5 evenly spaced values, end included
torch.tril(torch.ones(T, T))                     # (T, T), 1s on and below the diagonal, rest 0
F.one_hot(idx, num_classes=vocab_size)           # (B, T) -> (B, T, vocab_size)

#SHAPES
x.shape #(B, T, C)
x.dim() #3
x.numel() #B * T * C
x.view(B*T, C) #keeps reading order, changes shape
x.transpose(dim0 = 1, dim1 = 2) #(B, T, C) -> (B, C, T) changes reading order
x.contiguous() #makes memory match reading order (used before view)
x.split(split_size = C, dim = 2) #(B, T, 3C) -> (B, T, C). split_size is size of split
x.unsqueeze(dim = 1) #[1, 2, 3] -> [[1], [2], [3]] Adds extra dimension of size 1 at dim 
x.squeeze() #[[1, 2, 3]] -> [1, 2, 3] Removes any dimension of size 1
x.repeat(2, 3) #[1, 2, 3] -> [[1, 2, 3, 1, 2, 3, 1, 2, 3], 
#                             [1, 2, 3, 1, 2, 3, 1, 2, 3]] 2 copies in dim = 0, 3 copies in dim = 1

a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])
torch.cat([a, b], dim=1)       # APPEND joins along an existing dim: [[1, 2, 5, 6], [3, 4, 7, 8]]; (2, 2) -> (2, 4)
torch.stack([a, b], dim=0)     # LITERALLY STACK. joins along a new dim: (2, 2) and (2, 2) -> (2, 2, 2); shapes must match exactly
torch.gather(x, 1, index)      # picks x[i][index[i][j]]; output has index's shape, e.g. picks from top-k

#TENSOR OPERATIONS
# TENSOR OPERATIONS
a @ b                                   # matrix multiply; (B, T, C) @ (C, D) -> (B, T, D)
x.sum(dim=-1)                           # adds along the last dim; (B, T, C) -> (B, T)
x.sum(dim=-1, keepdim=True)             # same, but keeps it as size 1; (B, T, C) -> (B, T, 1)
x.mean(dim=-1, keepdim=True)            # average along dim, e.g. for LayerNorm
x.std(dim=-1)                           # spread along dim; divides by n - 1 by default
torch.tanh(x)                           # squashes each value into (-1, 1); same as x.tanh()
F.softmax(x, dim=-1)                    # each row -> probabilities that add up to 1
x.masked_fill(mask == 0, float('-inf')) # puts -inf wherever mask is 0, so softmax gives those 0



