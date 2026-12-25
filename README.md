# Deep Learning from Scratch

My code and notes from working through Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), building up from backpropagation to GPT-2.

<div align="center">
<img src="07-gpt/images/gpt-architecture.png" width="420" alt="The GPT architecture built in lecture 7">
</div>

## What's here

| Topic | What I built | Result |
|---|---|---|
| [Backpropagation](01-micrograd) | A small automatic differentiation engine | |
| [Bigram model](02-makemore-bigram) | Generates names one character at a time | |
| [MLP](03-makemore-mlp) | Neural network language model | dev loss 2.17 |
| [Initialisation and BatchNorm](04-makemore-batchnorm) | Why deep networks fail to train, and how to fix it | dev loss 2.11 |
| [GPT](07-gpt) | A 10.8M parameter transformer trained on Shakespeare | val loss 1.48 |
| [GPT-2](09-gpt2) | The 124M architecture, running OpenAI's weights | in progress |

I also rebuilt a small GPT from the architecture diagram, with some hints: [`rebuild.py`](07-gpt/rebuild.py). The [lecture 7 notebook](07-gpt/lecture7.ipynb) has my own tests of dropout, residual connections and attention.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

mkdir -p data
curl -o data/names.txt https://raw.githubusercontent.com/karpathy/makemore/master/names.txt
curl -o data/tiny-shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Run each script from inside its own folder.