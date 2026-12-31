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
Check that microbdh.py computes Eq. 6 and its gradients correctly.
Run it with `uv run checks/gradients.py`.

The checks use the real code of microbdh.py: all lines before the training starts.
"""

import os

import torch
import torch.nn.functional as F

import compare

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

def load_microbdh():
    compare.check_input()
    os.chdir(ROOT)
    source = open('microbdh.py').read()
    code, marker, _ = source.partition('# The Adam optimizer')
    assert marker, 'the start of the training code has moved'
    ns = {'__name__': 'microbdh'}
    exec(compile(code, 'microbdh.py', 'exec'), ns)
    return ns

def check_by_hand():
    """Two neurons, all weights 1, no normalization. The results on the right are from a calculation by hand."""
    ns = load_microbdh()
    V = ns['Value']
    ones = lambda: [V(1.0), V(1.0)]
    ns.update(n_neuron=2, synapses=[(1, 0), (0, 1)], rmsnorm=lambda x: x) # synapses: 1 -> 0 and 0 -> 1
    ns['state_dict'].update(Gx=ones(), Gy=ones(), Gs=ones(), wte=[[V(1.0), V(0.0)], [V(1.0), V(1.0)]],
                            lm_head=[[V(1.0), V(0.0)], [V(0.0), V(1.0)]])
    data = lambda values: [v.data for v in values]
    empty = [V(0), V(0)]
    # Token 0 makes Y = (1, 0), so X = (0, 1). The synapse from X (1) to Y (0) remembers this, the other one does not.
    logits, sigma, Y = ns['bdh'](0, empty)
    assert (data(logits), data(sigma), data(Y)) == ([0, 1], [0.5, 0], [0, 0])
    # Token 1 makes Y = (1, 1), so X = (1, 1). Neuron 1 reads the memory into neuron 0, which excites neuron 1.
    logits, sigma, Y = ns['bdh'](1, sigma)
    assert (data(logits), data(sigma), data(Y)) == ([2, 1], [0.75, 0.875], [0, 0.5])
    assert data(empty) == [0, 0] # the function does not change the memory that it gets
    print('hand calculation: ok')

def check_gradients(num_steps):
    """Compare the loss and all gradients with the matrix form in PyTorch, after num_steps of training."""
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    ns = load_microbdh()
    synapses = ns['synapses']
    # Give the lists Gx, Gy, and Gs the shape of a matrix with one row, so that the code below is the same for all parameters
    params = {name: w if name in ('wte', 'lm_head') else [w] for name, w in ns['state_dict'].items()}
    source, target = map(list, zip(*synapses))

    # Copy the parameters of microbdh.py into matrices
    P = {name: torch.tensor([[p.data for p in row] for row in params[name]]) for name in ('wte', 'lm_head')}
    for name in ('Gx', 'Gy', 'Gs'):
        P[name] = torch.zeros(ns['n_neuron'], ns['n_neuron'])
        P[name][target, source] = torch.tensor([p.data for p in params[name][0]])
    P['mask'] = torch.zeros(ns['n_neuron'], ns['n_neuron'])
    P['mask'][target, source] = 1

    # Train the matrices, then copy the results back
    options = {'n_layer': ns['n_layer'], 'decay': ns['decay']}
    model = lambda P, x: compare.bdh(P, x, **options)
    docs, chars = ns['docs'], ns['uchars']
    compare.train(model, P, docs, chars, num_steps)
    pick = lambda name, M: M if name in ('wte', 'lm_head') else M[target, source][None]
    for name, rows in params.items():
        for row, new_row in zip(rows, pick(name, P[name]).tolist()):
            for p, new in zip(row, new_row): p.data = new

    longest = max(docs, key=len)
    for doc in ('emma', longest): # the longest name also tests the recursion limit of Python
        tokens = [ns['BOS']] + [chars.index(c) for c in doc] + [ns['BOS']]
        sigma, losses = [ns['Value'](0)] * len(synapses), []
        for token_id, target_id in zip(tokens, tokens[1:]):
            logits, sigma, _ = ns['bdh'](token_id, sigma)
            losses.append(-ns['softmax'](logits)[target_id].log())
        loss = (1 / len(losses)) * sum(losses)
        for p in ns['params']: p.grad = 0
        loss.backward()

        for M in P.values(): M.grad = None
        x, y = compare.batch([doc], chars)
        expected = F.cross_entropy(model(P, x)[0], y[0])
        expected.backward()

        diffs = [torch.tensor(abs(loss.data - expected.item()))]
        for name, rows in params.items():
            grad = torch.tensor([[float(p.grad) for p in row] for row in rows])
            wanted = pick(name, P[name].grad)
            assert wanted.abs().max() > 1e-6, f'{name} gets no gradient, so this check proves nothing'
            diffs.append((grad - wanted).abs().max())
        worst = torch.stack(diffs).max().item() # the max of torch keeps nan, the max of Python does not
        print(f"{num_steps:3d} steps, {doc:15s} loss {loss.data:.4f}, largest difference in loss and gradients {worst:.1e}")
        assert worst < 1e-10 # also fails for nan

if __name__ == '__main__':
    check_by_hand()
    check_gradients(num_steps=0)
    check_gradients(num_steps=200)
    print('all checks: ok')
