# /// script
# dependencies = ["torch", "numpy"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""
Compare the loss of microbdh with other models on 1,000 names that no model sees in training.
Run it with `uv run checks/compare.py`. For longer training, add the number of steps at the end.

The models are in PyTorch matrix form, because many runs in pure Python are slow.
checks/gradients.py shows that the matrix form of BDH gives the same results as microbdh.py.
"""

import hashlib
import math
import os
import random
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn.functional as F

if not __debug__:
    raise SystemExit('the checks use assert: run them without -O and without PYTHONOPTIMIZE')

N_NEURON, N_SYNAPSE, N_LAYER, DECAY = 64, 16, 2, 0.5 # the same values as in microbdh.py

def rmsnorm(x):
    return x * ((x * x).mean(-1, keepdim=True) + 1e-5) ** -0.5

# --- the models: a function mapping parameters and tokens (batch, time) to logits (batch, time, vocab) ---

def bdh(P, tokens, n_layer=N_LAYER, decay=DECAY, norm=rmsnorm, stats=None):
    """Eq. 6 with full matrices. Row = target neuron i, column = source neuron j. P['mask'] is 1 where a synapse exists."""
    mask = P['mask']
    Gx, Gy, Gs = P['Gx'] * mask, P['Gy'] * mask, P['Gs'].relu() * mask
    B, T = tokens.shape
    sigma, logits = torch.zeros(B, *mask.shape, dtype=mask.dtype), []
    for t in range(T):
        Y = norm(P['wte'][tokens[:, t]].relu())
        X = (Y @ Gx.T).relu()
        new = 0
        for _ in range(n_layer):
            A = (sigma @ X[:, :, None])[:, :, 0]
            new = new + Y[:, :, None] * X[:, None, :] * Gs
            Y = norm((norm(A) @ Gy.T).relu() * X)
            if stats is not None: stats.append((t, X, Y))
            X = X + (Y @ Gx.T).relu()
        sigma = (sigma + new) * decay
        logits.append(norm(X) @ P['lm_head'].T)
    return torch.stack(logits, 1)

def gpt(P, tokens):
    """microgpt: 1 layer, 4 heads, 16 dimensions."""
    B, T = tokens.shape
    x = rmsnorm(P['wte'][tokens] + P['wpe'][:T])
    q, k, v = [(rmsnorm(x) @ P[name].T).view(B, T, 4, 4).transpose(1, 2) for name in ('wq', 'wk', 'wv')]
    future = torch.ones(T, T, dtype=torch.bool).triu(1)
    att = (q @ k.mT / 4 ** 0.5).masked_fill(future, -math.inf).softmax(-1)
    x = x + (att @ v).transpose(1, 2).reshape(B, T, 16) @ P['wo'].T
    x = x + (rmsnorm(x) @ P['fc1'].T).relu() @ P['fc2'].T
    return x @ P['lm_head'].T

def init_bdh(vocab_size):
    n, w = N_NEURON, lambda *shape, std=0.08: torch.randn(*shape) * std
    mask = torch.zeros(n, n)
    for j in range(n): mask[torch.randperm(n)[:N_SYNAPSE], j] = 1
    return {'wte': w(vocab_size, n).abs(), 'lm_head': w(vocab_size, n),
            'Gx': w(n, n, std=0.3), 'Gy': w(n, n, std=0.3), 'Gs': torch.ones(n, n), 'mask': mask}

def init_gpt(vocab_size):
    w = lambda *shape: torch.randn(*shape) * 0.08
    return {'wte': w(vocab_size, 16), 'wpe': w(16, 16), 'lm_head': w(vocab_size, 16), 'wq': w(16, 16), 'wk': w(16, 16),
            'wv': w(16, 16), 'wo': w(16, 16), 'fc1': w(64, 16), 'fc2': w(16, 64)}

# --- training and evaluation ---

def check_input():
    """Download input.txt if it is missing, and make sure that it is complete. Return its path."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'input.txt')
    if not os.path.exists(path):
        urllib.request.urlretrieve('https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt', path)
    checksum = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    assert checksum == '0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d', \
        'input.txt is not complete or has changes: delete it and run this again'
    return path

def load_names():
    names = [line.strip() for line in open(check_input()) if line.strip()]
    random.Random(42).shuffle(names)
    held_out = names[-1000:]
    test_names = set(held_out)
    return [name for name in names[:-1000] if name not in test_names], held_out # some names occur more than one time

def batch(names, chars):
    """Token ids and targets. Targets after the end of a name are -100, so the loss ignores them."""
    bos, rows = len(chars), [[chars.index(c) for c in name] for name in names]
    T = max(map(len, rows)) + 1
    x = torch.tensor([[bos] + r + [bos] * (T - 1 - len(r)) for r in rows])
    y = torch.tensor([r + [bos] + [-100] * (T - 1 - len(r)) for r in rows])
    return x, y

def train(model, P, names, chars, num_steps):
    """The training of microgpt: one name for each step, Adam, and a learning rate that decreases to zero."""
    params = [p.requires_grad_() for name, p in P.items() if name != 'mask']
    opt = torch.optim.Adam(params, lr=0.01, betas=(0.85, 0.99), eps=1e-8)
    for step in range(num_steps):
        opt.param_groups[0]['lr'] = 0.01 * (1 - step / num_steps)
        x, y = batch([names[step % len(names)]], chars)
        opt.zero_grad()
        F.cross_entropy(model(P, x)[0], y[0]).backward()
        opt.step()

VARIANTS = { # name: (model, parameter init, options)
    'microgpt': (gpt, init_gpt, {}),
    'microbdh': (bdh, init_bdh, {}),
    'microbdh without memory (decay = 0)': (bdh, init_bdh, {'decay': 0.0}),
    'microbdh without rmsnorm': (bdh, init_bdh, {'norm': lambda x: x}),
}

def run(name, seed, num_steps):
    """Train one model, then return its held-out loss and, for microbdh, some facts about its neurons."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    names, held_out = load_names()
    chars = sorted(set(''.join(names)))
    model, init, options = VARIANTS[name]
    P = init(len(chars) + 1)
    train(lambda P, x: model(P, x, **options), P, names, chars, num_steps)
    x, y = batch(held_out, chars)
    with torch.no_grad():
        stats = []
        logits = model(P, x, **options, **({'stats': stats} if name == 'microbdh' else {}))
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()
    facts = []
    for layer in range(N_LAYER if stats else 0):
        X, Y = [torch.stack([s[k] for s in stats[layer::N_LAYER]], 1) for k in (1, 2)]
        real = y >= 0
        facts += [(X[real] > 0).float().mean().item(), (Y[real] > 0).float().mean().item()]
        # overlap of the X of one token with the X of the token before it in the same name
        facts.append(F.cosine_similarity(X[:, 1:], X[:, :-1], dim=-1)[real[:, 1:]].mean().item())
    return loss, facts

def bigram_loss():
    """The best prediction from the last letter only: count all letter pairs in all training names."""
    names, held_out = load_names()
    pairs = lambda ds: [p for d in ds for p in zip('.' + d, d + '.')]
    count = Counter(pairs(names))
    total = Counter(a for a, _ in pairs(names))
    test = pairs(held_out)
    return -sum(math.log((count[p] + 1) / (total[p[0]] + 27)) for p in test) / len(test)

if __name__ == '__main__':
    num_steps, n_seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1000, 8
    load_names() # download one time, before the parallel runs
    print(f"held-out loss after {num_steps} steps: mean [min, max] of {n_seed} seeds")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        jobs = {name: [pool.submit(run, name, seed, num_steps) for seed in range(n_seed)] for name in VARIANTS}
        for name, futures in jobs.items():
            losses, facts = zip(*[f.result() for f in futures])
            print(f"{name:36s} {sum(losses) / n_seed:.3f} [{min(losses):.3f}, {max(losses):.3f}]", flush=True)
            if name == 'microbdh': mean_facts = [sum(f) / n_seed for f in zip(*facts)]
    print(f"{'bigram counts (all training names)':36s} {bigram_loss():.3f}")
    for layer in range(N_LAYER):
        x, y, overlap = mean_facts[3 * layer:3 * layer + 3]
        print(f"microbdh layer {layer + 1}: {x:.0%} of X and {y:.0%} of Y are active, cosine of X with the X of the previous token = {overlap:.2f}")
