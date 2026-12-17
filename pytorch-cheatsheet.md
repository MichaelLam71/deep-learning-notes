# PyTorch cheatsheet

Syntax I've learned, by topic. (L# = lecture where I first used it.)
Short entries for the easy stuff; worked examples for the things that confused me.

---

## Quick reference

| Code | What it does | L# |
|---|---|---|
| `torch.zeros((27, 27), dtype=torch.int32)` | tensor of zeros with a given shape and type | 2 |
| `torch.randn((27, 10), generator=g)` | random numbers from a normal distribution | 2 |
| `torch.linspace(-3, 0, 1000)` | 1000 evenly spaced values from -3 to 0 | 3 |
| `torch.randint(0, n, (32,), generator=g)` | 32 random integers in `[0, n)`, e.g. mini-batch indices | 3 |
| `x.shape` | the tensor's shape | 2 |
| `x.float()` | convert to floating point | 2 |
| `x.item()` | one-value tensor → plain Python number | 2 |
| `x.exp()`, `x.log()`, `torch.tanh(x)` | elementwise functions | 2 |
| `A @ B` | matrix multiply | 2 |
| `p.requires_grad = True` | track operations on `p` so its gradient can be computed | 2 |
| `loss.backward()` | compute gradients of `loss` for every tracked tensor | 2 |
| `x.detach()` | same values, cut off from the graph | 3 |

---

## Reproducible randomness (L2)

```python
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g)
```

- The generator only works if you **pass it** (`generator=g`) to every random call. Creating it and not passing it does nothing: results change every run.
- Same seed + same calls in the same order = same numbers. Changing the order of random calls changes everything after.

---

## Summing over a dimension: `sum(dim)` and `keepdim` (L2)

**Rule: the dimension you name is the one that gets added up and disappears.**

Every entry is `M[i, j]`: dim 0 is `i` (which row), dim 1 is `j` (which column).

```python
M = torch.tensor([[1., 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]])

M.sum()     # 45                      everything
M.sum(1)    # [ 6, 15, 24]            over j → one total per ROW
M.sum(0)    # [12, 15, 18]            over i → one total per COLUMN
```

Read `sum(1)` as "sum **over** index 1", not "sum row 1".

**`keepdim=True`** keeps the summed dimension as size 1 instead of removing it:

```python
M.sum(1)                # shape (3,)    [6, 15, 24]         a flat list, no direction
M.sum(1, keepdim=True)  # shape (3, 1)  [[6], [15], [24]]   a column
```

Use `keepdim=True` whenever you reduce and then combine the result with the original tensor (e.g. normalising rows). See broadcasting below for why.

Same rule for `mean(dim)`, `max(dim)`, `F.softmax(x, dim=1)`.

Use the tensor's `.sum()`, not Python's `sum(...)`: Python's version loops element by element.

---

## Broadcasting (L2)

When two tensors have different shapes, PyTorch **reuses the smaller one** until it fits, then works cell by cell.

**Rules:**
1. Line up the shapes from the **right**.
2. A missing dimension on the left counts as size 1.
3. Each pair must be equal, or one of them 1 (that one gets reused). Otherwise: error.

```python
t = torch.tensor([[1, 2],
                  [3, 4]])

t + 10                           # number reused everywhere       [[11, 12], [13, 14]]
t + torch.tensor([10, 20])       # (2,) acts as a ROW, reused down [[11, 22], [13, 24]]
t + torch.tensor([[10], [20]])   # (2,1) column, reused across    [[11, 12], [23, 24]]
```

**The trap:** a 1-D tensor `(n,)` always behaves like a **row**. So dividing by row totals without `keepdim` divides each *column* by the wrong total:

```python
P / P.sum(1, keepdim=True)   # (27,27)/(27,1): row i divided by row i's total  ✓
P / P.sum(1)                 # (27,27)/(27,):  column j divided by row j's total ✗ (no error!)
```

Square matrices hide this bug because both versions are shape-compatible.

**Habits:** print `.shape` before mixing shapes; check an invariant afterwards, e.g. `P.sum(1)` should be all 1s.

---

## Pairing rows with columns: `probs[torch.arange(n), Y]` (L2)

Picks, **for each example, the probability of the correct answer**. Two index lists are paired position by position:

```python
probs = torch.tensor([[0.1, 0.7, 0.2],
                      [0.5, 0.3, 0.2],
                      [0.3, 0.3, 0.4]])
Y = torch.tensor([1, 0, 2])          # correct answers

probs[torch.arange(3), Y]            # [probs[0,1], probs[1,0], probs[2,2]] = [0.7, 0.5, 0.4]
```

Same as `[probs[i, Y[i]] for i in range(3)]`, in one operation.

**Not the same as** `probs[:, Y]`, which takes every row with every column in `Y` → a `(3, 3)` table.

---

## Embeddings and `.view()` (L3)

`C` has one row per character. `C[X]` looks up a row for every index in `X`.

```python
X.shape        # (B, 3)       3 context characters per example
C[X].shape     # (B, 3, 10)   each character → 10 numbers
```

This equals one-hot × `C` (the one-hot just selects a row), without building the one-hot vectors.

**`.view()` regroups the same numbers into a new shape, without copying.** Here it writes each example's 3 embeddings side by side:

```
one example, (3, 2):         after .view(-1, 6), (6,):
'.' → [ 0.2, -1.1]
'e' → [ 0.7,  0.4]     →     [0.2, -1.1, 0.7, 0.4, -0.3, 1.5]
'm' → [-0.3,  1.5]
```

```python
emb = C[X].view(-1, block_size * emb_dim)   # (B, 30)
```

`-1` means "work this size out yourself". Avoid hard-coding `30`, so changing `block_size` or `emb_dim` doesn't break it.

---

## One-hot encoding (L2)

```python
xenc = F.one_hot(X, num_classes=27).float()   # 'c' (index 3) → [0, 0, 0, 1, 0, ..., 0]
```

- **Why not use the index directly?** The network multiplies inputs by weights, so index 26 would count as "26 times" index 1, a fake ordering. One-hot gives each character its own slot.
- **`.float()` is needed:** `one_hot` returns integers, and integer @ float tensors errors.
- `one_hot(x) @ W` just **selects row x of W**. Real models skip the one-hot and index directly (`C[X]`, `nn.Embedding`).
- **Targets don't need one-hot:** they're only used to look up the correct answer's probability (pairing trick above).

---

## Logits, softmax, cross-entropy (L2–3)

**Logits** = the raw numbers the network outputs, any real value. Interpreted as log-counts.

**Softmax** = turn logits into probabilities, row by row:

```python
counts = logits.exp()                          # all positive (like counts N)
probs = counts / counts.sum(1, keepdim=True)   # each row sums to 1 (like P)
# same as: probs = F.softmax(logits, dim=1)
```

Adding the same number to every logit in a row doesn't change the probabilities.

**Cross-entropy / negative log-likelihood** = minus the log of the probability given to the correct answer, averaged:

```python
loss = -probs[torch.arange(n), Y].log().mean()
# same as:
loss = F.cross_entropy(logits, Y)   # takes RAW logits, not probs
```

| Probability of correct answer | Loss |
|---|---|
| 1.0 | 0 |
| 0.5 | 0.69 |
| 0.04 | 3.2 |
| → 0 | → ∞ |

Uniform guessing over 27 characters: $\ln 27 \approx 3.30$.

**Prefer `F.cross_entropy`:** faster, and safe for large logits (`exp(100)` overflows to `inf`; it subtracts each row's max first, which doesn't change the probabilities).

---

## Sampling: `torch.multinomial` (L2)

```python
ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
```

Picks an index with probability given by `p`.

**Use `.item()` before dictionary lookups:** `itos[tensor(5)]` fails (a tensor's hash isn't its value). Use `itos[ix.item()]`, or `idxs.tolist()` for many.

---

## Gradients: zeroing, updating, no_grad (L1–3)

**Gradients accumulate** (`+=`) across `backward()` calls, so reset them before each one:

```python
for p in params:
    p.grad = None        # in PyTorch's optimisers: optimizer.zero_grad()
loss.backward()
```

Without this, each step adds onto stale gradients from weights you've already moved away from.

**Update `.data`, not the tensor itself:**

```python
p.data += -lr * p.grad   # ✓ changes the parameter's numbers in place
p += -lr * p.grad        # ✗ (in micrograd) creates a new object; model unchanged
```

**No graph when you don't need gradients** (evaluation, sampling), which is faster:

```python
@torch.no_grad()
def evaluate(...): ...

with torch.no_grad():
    ...
```

---

## Training loop template (L3)

```python
for i in range(max_steps):
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)   # mini-batch
    logits = forward(params, Xtr[ix])                                  # forward
    loss = F.cross_entropy(logits, Ytr[ix])
    for p in params:                                                   # zero grad
        p.grad = None
    loss.backward()                                                    # backward
    lr = 0.1 if i < max_steps // 2 else 0.01                           # decay
    for p in params:                                                   # update
        p.data += -lr * p.grad
    if i % 10_000 == 0:
        print(i, loss.item())                                          # print rarely
```

---

## Python traps (not PyTorch, but they bit me)

- **Looping over a string gives characters:** `for name in 'andrejq'` → `'a', 'n', ...`. Use `['andrejq']`.
- **`'<S>' + name` is one string**, so `<S>` splits into 3 characters. Use `['<S>'] + list(name)`.
- **`__radd__` / `__rmul__` must put `self` first** (`return self + other`), or they call themselves forever. `__rsub__` isn't commutative: `other - self = -self + other`.
- **Relative paths** are relative to the notebook's folder: `../data/names.txt` goes up one level.