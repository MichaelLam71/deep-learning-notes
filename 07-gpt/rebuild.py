import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
with open('../data/tiny-shakespeare.txt', 'r', encoding = 'utf-8') as f:
    text = f.read()

vocab = sorted(list(set(text)))
vocab_size = len(vocab)



#Hyper-parameters
batch_size = 32 #B
block_size = 8 #T
n_block = 3
n_head = 4
n_embd = 32 #C
device = 'mps' if torch.mps.is_available() else 'cpu'
num_iters = 5000
eval_iters = 500
lr = 1e-3
p = 0.0

#Tokenization
stoi = {c: i for i, c in enumerate(vocab)}
itos = {i: c for c, i in stoi.items()}

encode = lambda s: [stoi[c] for c in s]
decode = lambda s: ''.join([itos[i] for i in s])


'''
Gets a batch of size batch_size
- Returns x, y (characters)
'''

d = torch.tensor(encode(text))
n = int(0.9 * len(text))
train, val = d[:n], d[n:]

def get_batch(split):
    data = train if split == 'train' else val
    if block_size >= len(data):
        raise ValueError('Block size too large!')
    idxs = torch.randint(0, len(data) - block_size, (batch_size, )) #use tuple!
    xb = torch.stack([data[idx:idx + block_size] for idx in idxs])
    yb = torch.stack([data[idx + 1:idx + block_size + 1] for idx in idxs])
    return xb.to(device), yb.to(device) #(B, T)

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_size = n_embd // n_head
        self.keys = nn.Linear(n_embd, self.head_size, bias = False)
        self.query = nn.Linear(n_embd, self.head_size, bias = False)
        self.value = nn.Linear(n_embd, self.head_size, bias = False)
        self.dropout = nn.Dropout(p)
        self.register_buffer('tril', torch.tril(torch.ones((block_size, block_size))))

    def forward(self, x): 
        B, T, C = x.shape #x: (B, T, C)
        k, q, v = self.keys(x), self.query(x), self.value(x) #(B, T, head_size)
        wei = k @ q.transpose(-1, -2) * self.head_size ** -0.5#(B, T, T)
        wei = torch.masked_fill(wei, self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim = -1) #-1 means move across columns
        wei = self.dropout(wei)
        out = wei @ v 
        return out #(B, T, head_size)

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Head() for _ in range(n_head)])
        self.linear = nn.Linear(n_embd, n_embd) #mixes head results
        self.dropout = nn.Dropout(p)
    def forward(self, x):
        x = torch.cat([head(x) for head in self.heads], dim = -1)
        x = self.linear(x)
        x = self.dropout(x)
        return x

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(n_embd, 4 * n_embd) #4 times was used in 2017 paper
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(p)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward()
        self.mha = MultiHeadAttention()

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.pos_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_block)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, xb, yb = None):
        B, T = xb.shape
        tok_emb = self.token_embedding(xb) #(B, T, C)
        pos_emb = self.pos_embedding(torch.arange(T, device = device)) #(T, C)
        x = tok_emb + pos_emb #(B, T, C) by broadcasting
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x).transpose(-1, -2) #B, C, T (required for cross_entropy)
        if yb is not None:
            loss = F.cross_entropy(logits, yb)
        else:
            loss = None
        out = F.softmax(logits, dim = -2)
        return loss, out

    def generate(self, idx, max_new_tokens): #idx: B, T
        for _ in range(max_new_tokens):
            idx_crop = idx[:, -block_size:]
            loss, out = self(idx_crop) #B, C, T
            char_idx = torch.multinomial(out[:, :, -1], 1) #B, 1
            idx = torch.cat([idx, char_idx], dim = 1)
        return decode(idx[0].tolist())

Model = GPT().to(device)
optimizer = optim.Adam(Model.parameters(), lr = lr)

@torch.no_grad
def estimate_loss(eval_iters):
    Model.eval()
    res = {}
    splits = ['train', 'val']
    for split in splits:
        arr = []
        for i in range(eval_iters):
            xb, yb = get_batch(split)
            loss, out = Model(xb, yb)
            arr.append(loss.item())
        res[split] = torch.tensor(arr).mean()
    Model.train()
    return res

#Training
for iter in range(num_iters):
    xb, yb = get_batch(split = 'train')
    loss, out = Model(xb, yb)
    Model.zero_grad()
    loss.backward()
    optimizer.step()
    if iter % 500 == 0 or iter == num_iters - 1:
        train_loss, val_loss = estimate_loss(eval_iters)['train'], estimate_loss(eval_iters)['val']
        print(f'iter: {iter}, train loss: {train_loss.item()}, val loss: {val_loss.item()}')

#Generate
Model.eval()
start = torch.zeros((1, 1), dtype = torch.int64, device = device)
print(Model.generate(start, 100))



    

            























        









        



