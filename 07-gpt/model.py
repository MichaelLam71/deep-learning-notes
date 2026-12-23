import torch
import matplotlib.pyplot as plt
import torch.nn as nn
from torch.nn import functional as F


with open('../data/tiny-shakespeare.txt', 'r', encoding = 'utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)

#Hyperparameters
torch.manual_seed(1337)
batch_size = 64 #Parallel examples processed
block_size = 256 #context size
n_embed = 384 #Features per characters
max_iters = 5000
eval_iters = 200
n_head = 6
n_block = 6
lr = 1e-3
dropout = 0.2
device = 'mps' if torch.mps.is_available() else 'cpu'

#Tokenizer
stoi = {c:i for i, c in enumerate(chars)}
itos = {i:c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])


data = torch.tensor(encode(text))
n = int(0.9 * len(data))
train_data = data[:n]
test_data = data[n:]

def get_batch(split):
    data = train_data if split == 'train' else test_data
    ix = torch.randint(len(data) - block_size, (batch_size,), )

    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i+1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.query = nn.Linear(n_embed, head_size, bias = False)
        self.key = nn.Linear(n_embed, head_size, bias = False)
        self.value = nn.Linear(n_embed, head_size, bias = False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) #belongs to model (moves to device), but don't train

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)   #(B, T, head_size)
        wei = q @ k.transpose(-1, -2) * k.shape[-1] ** -0.5   # (B, T, T) affinities, scaled by 1/sqrt(head_size)
        wei = torch.masked_fill(wei, self.tril[:T, :T] == 0, float('-inf'))   # (B, T, T) block the future
        wei = F.softmax(wei, dim=-1)                          # (B, T, T) each row sums to 1
        wei = self.dropout(wei)                               # Shuts-off some random neurons during each pass to prevent overfitting
        out = wei @ v                                         # (B, T, head_size) weighted mix of past values
        return out
    
class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)]) #nn.ModuleList holds submodules in a list, so they are actually trained
        self.projection = nn.Linear(head_size * n_head, n_embed)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        #.cat() is like .extend()
        out = torch.cat([h(x) for h in self.heads], dim = -1) #[B, T, head_size * n_head]
        out = self.projection(out) #Allow heads to mix
        out = self.dropout(out)
        return out

class FeedForward(nn.Module): #Lets the model think about info gathered after attention
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(n_embed, n_embed)
        self.l2 = nn.Linear(n_embed, n_embed)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.l1(x)
        x = self.relu(x)
        x = self.l2(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    def __init__(self, n_embed, n_head):
        super().__init__()
        head_size = n_embed // n_head
        self.sa_head = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa_head(self.ln1(x)) #Residual connection
        x = x + self.ffwd(self.ln2(x)) #Residual connection
        return x

''' Note
- Residual connections help with deep networks
- The block learns a change to make, instead of re-writing
- Without x +, a badly trained block would wipe out everything learned before it
'''



class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed = n_embed, n_head = n_head) for _ in range(n_block)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size) 

    def forward(self, idx, target = None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx) #shape = (B, T, C), but cross_entropy requires C to be 2nd dim 
        pos_emb = self.position_embedding_table(torch.arange(T, device = device)) #(T, C)
        x = tok_emb + pos_emb #(B,T,C)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x) #(B, T, vocab_size)

        if target is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            target = target.view(B*T)
            loss = F.cross_entropy(logits, target)
        return logits, loss

    def generate(self, idx, max_new_tokens): 
        for _ in range(max_new_tokens):
            idx_crop = idx[:, -block_size:] #Limit idx to block_size in length (since we keep adding during generation)
            logits, loss = self(idx_crop) #[B, T, C], but we want [B, C] for last index
            logits = logits[:, -1, :] #shape [B, C]
            probs = F.softmax(logits, dim = -1)
            idx_next = torch.multinomial(probs, num_samples = 1) #[B, T]
            idx = torch.cat((idx, idx_next), dim = 1) #[B, T] + [B, 1]
        return idx #[B, T+1]







 
