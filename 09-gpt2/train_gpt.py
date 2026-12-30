from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
import math
import inspect
import time
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


torch.manual_seed(1337)
@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768

class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4*  config.n_embd)
        self.gelu = nn.GELU(approximate = 'tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.n_embd = config.n_embd

        #key, query, value in one tensor
        self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd) #mixes head results
        self.c_proj.NANOGPT_SCALE_INIT = 1
        #self.register_buffer('bias', torch.tril(torch.ones((config.block_size, config.block_size)))) #Not needed after flash attention

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        head_size = C//self.n_head
        qkv = self.c_attn(x)                                     # (B, T, 3C)
        q, k, v = qkv.split(self.n_embd, dim = -1)               # Three (B, T, C) tensors
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2) # (B, T, C) -> (B, T, n_head, head_size) -> (B, n_head, T, head_size) 
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2) # (B, num_head, T, head_size)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2) # (B, num_head, T, head_size)

        '''STANDARD ATTENTION
        att = q @ k.transpose(-1, -2) * head_size ** -0.5        # (B, num_head, T, T)
        att = torch.masked_fill(att, self.bias[:T, :T] == 0, float('-inf')) 
        att = torch.softmax(att, -1)
        att = att @ v                                            # (B, num_head, T, head_size)

        - This is slow because T, T is very large.
        - It has to take many trips from on-chip memory and HBM on GPU
        '''


        att = F.scaled_dot_product_attention(q, k, v, is_causal = True) #is_causal does the masking
        '''FLASH ATTENTION
        - Flash attention never stores T, T. Computes attention using on-chip memory using running soft-max
        - This can't be done by a compiler since it's different algorithmically. 130ms -> 96ms
        '''
        att = att.transpose(1, 2).contiguous().view(B, T, C)     # Combine heads(B, T, num_head, head_size) -> (B, T, C)
        out = self.c_proj(att)                                   # Mix heads
        return out

class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x 

class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(wte = nn.Embedding(config.vocab_size, config.n_embd),                 #Word token embeddings
                                              wpe = nn.Embedding(config.block_size, config.n_embd),                 #Word position embeddings
                                              h = nn.ModuleList(Block(self.config) for _ in range(config.n_layer)), #Blocks
                                              ln_f = nn.LayerNorm(config.n_embd)))                                  #Layer Norm
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias = False)                                    #Dominant matrix multiplication (slowest)

        #Parameter sharing scheme
        self.transformer.wte.weight = self.lm_head.weight

        #Initialization
        self.apply(self._init_weights)
    def _init_weights(self, module):
        std = 0.02
        if hasattr(module, 'NANOGPT_SCALE_INIT'):    #Residual connection init
            std *= (2 * self.config.n_layer) ** -0.5 #2 times because there are 2 per block 
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean = 0.0, std = std)
            if module.bias is not None: 
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean = 0.0, std = std)

    def forward(self, idx, targets = None): #targets is (B, T)
        B, T = idx.shape
        assert T <= self.config.block_size
        token_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(torch.arange(0, T, device = idx.device))
        x = token_emb + pos_emb #(B, T, C)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) #(B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            loss = F.cross_entropy(logits.transpose(-1, -2), targets)
        return logits, loss

    # from_pretrained is from Karpathy's build-nanogpt: https://github.com/karpathy/build-nanogpt
    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])
        return model

    
    def configure_optimizers(self, weight_decay, learning_rate, device):
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        #Create optim groups. Only 2D parameters will be decayed
        #i.e. in matmuls and embedding. Layernorm and biases don't
        decay_params = [p for pn, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for pn, p in param_dict.items() if p.dim() < 2]

        optim_groups = [{'params': decay_params, 'weight_decay': weight_decay}, 
                        {'params': nodecay_params, 'weight_decay': 0.0}]

        #Fused only available on cuda. Makes it faster by updating parameters all at once
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and 'cuda' in device
        optimizer = torch.optim.AdamW(optim_groups, lr = learning_rate, betas = (0.90, 0.95), eps = 1e-8, fused = use_fused)
        return optimizer

class DataLoader:
    def __init__(self, B, T, process_rank, num_process):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_process = num_process
        
        enc = tiktoken.get_encoding('gpt2')
        with open('../data/tiny-shakespeare.txt', 'r', encoding = 'utf-8') as f:
            text = f.read()
        self.tokens = enc.encode(text)
        if self.process_rank == 0:
            print(f'Number of tokens: {len(self.tokens)}')
        self.start = process_rank * B * T

    def get_batch(self):
        B, T = self.B, self.T
        if self.start + B * T * self.num_process >= len(self.tokens):
            self.start = self.process_rank * B * T
        buffer = torch.tensor(self.tokens[self.start:self.start + B*T + 1], device = device)
        x, y = buffer[:-1].view(B, T), buffer[1:].view(B, T)
        self.start += B * T * self.num_process #No interval is skipped or overlapping
        return x, y

#DISTRIBUTED DATA PARALLEL
ddp = int(os.environ.get('RANK', -1)) != -1

if ddp: #using torchrun
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    if torch.cuda.is_available():
        backend = 'nccl'
        device = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
    else:
        backend = 'gloo'
        device = 'cpu'
    dist.init_process_group(backend = backend)
    master_process = ddp_rank == 0
else: #not using torchrun
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    print(f'using device: {device}')

device_type = 'cuda' if device.startswith('cuda') else device

#Gradient accumulation to pass massive batches
B = 4
T = 256
total_batch_size = B * T * 4 #2**19
assert total_batch_size % (B * T * ddp_world_size) == 0
grad_accum_steps = total_batch_size // (B * T * ddp_world_size)
if master_process:
    print(f'total desired batch size: {total_batch_size}')
    print(f'grad accum steps: {grad_accum_steps}')
 
Loader = DataLoader(B, T, process_rank = ddp_rank, num_process = ddp_world_size)
model = GPT(GPTConfig(vocab_size=50304, n_layer=2, n_embd=128, n_head=4))
#+47 to get 50304, a much nicer number. Model learns to give extra tokens near-zero probability. (96ms -> 93ms)
model.to(device)
if device_type == 'cuda':
    model = torch.compile(model) 
    # Reads the whole forward pass first, then fuses small operations into one kernel each,
    # so data goes to and from GPU memory fewer times. Also cuts Python overhead.
    # First step is slow (compiling). 300 ms -> 130 ms per step.

    torch.set_float32_matmul_precision('high')
    # - Tensors stay FP32. Matmul in TF32
    # - Uses TF32, 10 mantissa bits. Less precise than default FP32.
    # - 1000ms -> 330ms

if ddp:
    if device.startswith('cuda'):
        model = DDP(model, device_ids=[ddp_local_rank])
    else:
        model = DDP(model) #averages gradients of batches during backprop



'''Model Training (Reproduced from details in gpt3 paper)
- Linear warmup + cosine decay LR
- Betas = (0.90, 0.95)
- eps = 1e-8
Not included: batch size scheduling. (Used because early big batches are wasted computing
accurate gradients, since the model is still learning simple things) 
'''
max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 10
max_steps = 50

def get_lr(step):
    if step <= warmup_steps: #Linear warmup
        m, b = (max_lr - min_lr)/warmup_steps, min_lr
        lr = m * step + b
    else: #Cosine
        A, B, T, phi = (max_lr - min_lr)/2, (max_lr + min_lr)/2, (max_steps - warmup_steps), warmup_steps
        lr = A * math.cos(math.pi/T * (step - phi)) + B
    return lr

#Training
raw_model = model.module if ddp else model
optimizer = raw_model.configure_optimizers(weight_decay = 0.1, learning_rate = 6e-4, device = device)
for step in range(max_steps):
    t0 = time.time()
    loss_accum = 0.0
    optimizer.zero_grad()
    lr = get_lr(step)
    for param_groups in optimizer.param_groups:
        param_groups['lr'] = lr
    #accumulate gradients to fit larger batches
    for micro_step in range(grad_accum_steps):
        x, y = Loader.get_batch()
        with torch.autocast(device_type = device_type, dtype = torch.bfloat16, enabled = (device_type == 'cuda')): 
        #matmul in bfloat16 (7 mantissa bits), weights stay FP32. 330ms -> 300ms
            logits, loss = model(x, y)
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()
        if ddp:
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1) #only averages gradients over all copies on the last batch, for efficiency 
        loss.backward()
    if ddp:
        dist.all_reduce(loss_accum, op = dist.ReduceOp.SUM) #average loss_accum over all copies. Can't use .AVG with gloo
        loss_accum /= ddp_world_size 
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0) #prevent model getting shocked by large gradients
    optimizer.step()
    if device_type == 'cuda':
        torch.cuda.synchronize()
    elif device_type == 'mps':
        torch.mps.synchronize()
    t1 = time.time()
    dt = (t1 - t0) * 1000
    tokens_per_sec = (B * T * grad_accum_steps * ddp_world_size) / (t1 - t0)
    if master_process:
        print(f'step {step} | loss: {loss_accum.item():.4f} | norm: {norm.item():.2f} | dt: {dt:.0f} ms | tok/s: {tokens_per_sec:.0f}')

    
if ddp:
    dist.destroy_process_group()

'''
Model = GPT.from_pretrained('gpt2')
Model.eval()
Model.to(device)


num_return_sequences = 5
max_length = 30

#generate text
enc = tiktoken.get_encoding('gpt2')
tokens = enc.encode("Hello, I'm a language model,")
tokens = torch.tensor(tokens, dtype = torch.int64) #(8, ) there are 8 tokens
tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1) #Replicate 5 times. (5, 8)
x = tokens.to(device)

torch.manual_seed(42)
while x.size(1) < max_length:
    with torch.no_grad():
        logits, _ = Model(x) #(B, T, vocab_size)
        logits = logits[:, -1, :] #(B, vocab_size)
        probs = F.softmax(logits, -1)
        topk_probs, topk_indices = torch.topk(probs, 50, -1)
        ix = torch.multinomial(topk_probs, 1) #(B, 1)
        xcol = torch.gather(topk_indices, -1, ix)
        x = torch.cat([x, xcol], dim = 1)

for row in x:
    tokens = row.tolist()
    sentence = enc.decode(tokens)
    print('>' + sentence)

'''






