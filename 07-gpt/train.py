import torch
from model import *

torch.manual_seed(1337)



#Data
data = torch.tensor(encode(text))
n = int(0.9 * len(data))
train_data = data[:n]
test_data = data[n:]

def get_batch(split):
    data = train_data if split == 'train' else test_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i+1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


Model = GPT().to(device)
optimizer = torch.optim.AdamW(Model.parameters(), lr)

#Average the loss over eval_iters batches, for both splits
@torch.no_grad()
def estimate_loss():
    Model.eval()    #Dropout off
    out = {}
    for split in ['train', 'test']:
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = Model(X, Y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    Model.train()   #Dropout back on
    return out


#Training
best_val = float('inf')
for iter in range(max_iters):
    xb, yb = get_batch('train')
    logits, loss = Model(xb, yb)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if iter % 500 == 0 or iter == max_iters - 1:
        l = estimate_loss()
        print(f"step {iter}: train {l['train']:.4f}, val {l['test']:.4f}")
        if l['test'] < best_val:    #Best so far, so save it
            best_val = l['test']
            torch.save(Model.state_dict(), 'gpt.pt')