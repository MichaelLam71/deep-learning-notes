import torch
import torch.nn as nn
import torch.nn.functional as F
from placeholders import *


# ==================== MAKING TENSORS ====================

torch.tensor(data, dtype=torch.float32)            # from a list, scalar, tuple or numpy array
torch.zeros(shape, dtype=torch.float32)            # shape of 0s
torch.ones(shape)                                  # shape of 1s
torch.randn(shape, generator=g)                    # shape, from a normal distribution (mean 0, std 1)
torch.randint(0, vocab_size, shape, generator=g)   # shape of whole numbers from low to high - 1
torch.arange(T)                                    # [0, 1, ..., T-1]; also (start, end, step), end not included
torch.linspace(0, 1, steps=5)                      # 5 evenly spaced values, end included
torch.tril(torch.ones(T, T))                       # (T, T), 1s on and below the diagonal, rest 0
F.one_hot(idx, num_classes=vocab_size)             # (B, T) -> (B, T, vocab_size)


# ==================== SHAPES ====================

x.shape                                            # (B, T, C)
x.dim()                                            # 3
x.numel()                                          # B * T * C
x.view(B*T, C)                                     # keeps reading order, changes shape
x.transpose(dim0=1, dim1=2)                        # (B, T, C) -> (B, C, T) changes reading order
x.contiguous()                                     # makes memory match reading order (used before view)
x.tolist()                                         # converts tensor into a python list
x.numpy()                                          # converts tensor into a numpy array. needs detach() if on gradients are tracked
x.split(split_size=C, dim=2)                       # (B, T, 3C) -> three (B, T, C). split_size is size of split
x.unsqueeze(dim=1)                                 # [1, 2, 3] -> [[1], [2], [3]] Adds extra dimension of size 1 at dim
x.squeeze()                                        # [[1, 2, 3]] -> [1, 2, 3] Removes any dimension of size 1. Note: Safer to specify dim
x.repeat(2, 3)                                     # [1, 2, 3] -> [[1, 2, 3, 1, 2, 3, 1, 2, 3],
                                                   #               [1, 2, 3, 1, 2, 3, 1, 2, 3]]
                                                   # 2 copies in dim = 0, 3 copies in dim = 1

a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])
torch.cat([a, b], dim=1)                           # APPEND joins along an existing dim: [[1, 2, 5, 6], [3, 4, 7, 8]]; (2, 2) -> (2, 4)
torch.stack([a, b], dim=0)                         # LITERALLY STACK. joins along a new dim: (2, 2) and (2, 2) -> (2, 2, 2); shapes must match exactly
torch.gather(x, 1, index)                          # picks x[i][index[i][j]]; output has index's shape, e.g. picks from top-k


# ==================== TENSOR OPERATIONS ====================

a @ b                                              # matrix multiply; (B, T, C) @ (C, D) -> (B, T, D)
x.sum(dim=-1)                                      # adds along the last dim; (B, T, C) -> (B, T)
x.sum(dim=-1, keepdim=True)                        # same, but keeps it as size 1; (B, T, C) -> (B, T, 1)
x.mean(dim=-1, keepdim=True)                       # average along dim, e.g. for LayerNorm
x.std(dim=-1)                                      # spread along dim; divides by n - 1 by default
torch.tanh(x)                                      # squashes each value into (-1, 1); same as x.tanh()
F.softmax(x, dim=-1)                               # each row -> probabilities that add up to 1
x.masked_fill(mask == 0, float('-inf'))            # puts -inf wherever mask is 0, so softmax gives those 0


# ==================== GRADIENTS AND TRAINING ====================

model.parameters()                                 # returns generator object, an iterable
for p in model.parameters():                       # p are tensors
    p.requires_grad = True                         # Track gradients
    p.grad                                         # Gradient of loss wrt to weight
    p.data += -lr * p.grad                         # operation on p without gradient tracking
x.detach()                                         # same number, same memory but gradient not tracked
with torch.no_grad(): ...                          # turns off gradient tracking for the block

@torch.no_grad()                                   # turns off gradient tracking for function
def estimate_loss(): ...

loss = F.cross_entropy(logits, targets)
# Rule: takes in raw logits (no softmax), and integer targets (index)
# Returns negative log likelihood.
# logits.shape is (A, X, B, C, ...) while targets.shape is (A, B, C, ...), where X is the number of possible answers

groups = [{'params': decay_params,   'weight_decay': 0.1},
          {'params': nodecay_params, 'weight_decay': 0}]
torch.optim.AdamW(params=groups, lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
# params: model.parameters() (one group), or list of group dicts
# if lr, betas, eps, weight_decay not specified in groups, the default global value is used
optimizer.zero_grad()                              # zeros all gradients
optimizer.step()                                   # updates each weight using p.grad; SGD: w -= lr * grad; AdamW: uses running averages of grad
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # Prevents unlucky batches 'shocking' the weights
model.train()                                      # training mode: dropout on, BatchNorm uses batch stats (the default)
model.eval()                                       # evaluation mode: dropout off, BatchNorm uses running stats; doesn't stop gradients, use no_grad() too

sd = model.state_dict()                            # A dictionary of weight name: weight
torch.save(sd, 'model.pt')                         # saves state dict as a file

sd = torch.load('model.pt', map_location='cpu')    # reads the state dict file
model.load_state_dict(sd)                          # loads weights into model


# ==================== BUILDING MODEL ====================

class Block(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x): ...

fc = nn.Linear(in_features=vocab_size, out_features=n_embd)
nn.ReLU()
nn.GELU(approximate='tanh')
nn.Embedding(num_embeddings=vocab_size, embedding_dim=n_embd)
nn.LayerNorm(n_embd)                               # Normalize
nn.Dropout(p=0.5)                                  # sets random neurons to zero (regularization)
nn.Sequential(nn.Linear(C, 4*C), nn.ReLU(), nn.Linear(4*C, C))                      # Takes layer module as arg
nn.ModuleList([nn.Linear(C, 4*C), nn.ReLU(), nn.Linear(4*C, C)])                    # holds sub-modules in a list. registers layers so they're trained.
nn.ModuleDict({'wte': nn.Embedding(vocab_size, n_embd),
               'wpe': nn.Embedding(block_size, n_embd)})                            # similar to above. holds named sub-modules in a dict
model.register_buffer('mask', torch.tril(torch.ones(T, T)))                          # belongs to model, but don't train
fc.weight                                          # weight tensor. Note: stored as (out, in)
fc.bias                                            # bias tensor
model.apply(fn)                                    # applies the function <fn> to all layers
torch.nn.init.zeros_(fc.weight)                    # initializes tensor numbers to be zero
torch.nn.init.normal_(fc.bias, mean=100, std=15)   # initializes tensor numbers to be normal


# ==================== TOKENS AND GENERATING ====================

import tiktoken

enc = tiktoken.get_encoding('gpt2')
tokens = enc.encode(text)                          # text is 'Hello World'
chars = enc.decode(tokens)                         # get back 'Hello World'
topk_probs, topk_idx = torch.topk(probs, k=50, dim=-1)       # value AND index of top k largest elements
torch.multinomial(topk_probs, num_samples=1, replacement=True)


# ==================== SPEED AND HARDWARE ====================

import time

torch.cuda.is_available()
torch.backends.mps.is_available()
obj = obj.to(device)                               # works for anything with .to(): models, layers and tensors

torch.set_float32_matmul_precision('high')
# Tensors stay FP32. Matmul in TF32
# only works on NVIDIA GPUs (A100+)
# Uses TF32, 10 mantissa bits. Less precise than default FP32.

with torch.autocast(device_type=device_type, dtype=torch.bfloat16): ...
# Safe & slow calculations converted to bfloat16 (nn.Linear, @, attention etc)
# Others stay float32 (e.g. softmax, log, exp, cross_entropy)
# Note: the weights don't change

torch.compile(model)
# Reads the whole forward pass first, then fuses small operations into one kernel each,
# so data goes to and from GPU memory fewer times. Also cuts Python overhead.

F.scaled_dot_product_attention(q, k, v, is_causal=True)      # is_causal does the masking
# Flash attention never stores T, T. Computes attention using on-chip memory using running soft-max
# This can't be done by a compiler since it's different algorithmically.

time.time()                                        # current time, in seconds
torch.cuda.synchronize()                           # makes cpu wait for gpu to finish. needed for timing.
torch.mps.synchronize()                            # same, on Mac


# ==================== DISTRIBUTED (DDP) ====================

import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ddp = os.environ.get('RANK', -1) != -1
ddp_world_size = int(os.environ['WORLD_SIZE'])     # Total number of copies
ddp_rank = int(os.environ['RANK'])                 # Global ranking among copies
ddp_local_rank = int(os.environ['LOCAL_RANK'])     # Local ranking among copies
dist.init_process_group(backend='nccl')            # Connects this copy to others during torchrun. backend = 'gloo' for CPU
DDP(model, device_ids=[ddp_local_rank])            # wraps model: syncs starting weights, then averages gradients across copies during backward()
model.require_backward_grad_sync = True            # gradients are averaged with other copies (default to DDP)
dist.all_reduce(x, op=dist.ReduceOp.SUM)           # Combines tensor across all copies, and gives every copy the result.
dist.destroy_process_group()                       # Disconnects copies, so program exits cleanly


# ==================== REINFORCEMENT LEARNING AND DATA ====================

from torch.distributions import Normal
from torch.utils.data import DataLoader

my_dist = Normal(0, 1)
x1 = my_dist.sample()                              # generates 1 sample from my_dist
my_dist.log_prob(x1)                               # log(prob density) of generating x1
my_dist.entropy()                                  # how much distribution varies
torch.clamp(x, min=-1, max=1)                      # clamps values in x to be in [min, max]
nn.Parameter(torch.zeros((42, 42)))                # turns tensor into something trainable
F.mse_loss(pred, target)                           # mean of (pred - target)^2
loader = DataLoader(data, batch_size=64, shuffle=True)   # splits data into batches, hands over in a loop

