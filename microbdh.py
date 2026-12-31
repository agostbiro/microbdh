"""
Self-contained implementation of a BDH (Dragon Hatchling) model.
Includes training on a toy dataset and text generation.
This file is the graph form of BDH: neurons, synapses, and local rules (Eq. 6 of https://arxiv.org/abs/2509.26507).
Implemented in pure Python without dependencies.

Based on microgpt by @karpathy
https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95
"""

import os
import math
import random

# Make the results deterministic
random.seed(42)

# The dataset is a list of 32,033 first names, one for each line.
# Download it if it is missing, then load and shuffle the names.
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# The tokenizer gives each character an integer (its token id), so that the model can work with text.
# The unique characters in the dataset become token ids 0..n-1.
uchars = sorted(set(''.join(docs)))
# Token id for the special Beginning of Sequence (BOS) token, which also marks the end of a name
BOS = len(uchars)
# Total number of unique tokens, +1 is for BOS
vocab_size = len(uchars) + 1
print(f"vocab size: {vocab_size}")

# Autograd: a Value remembers how it was calculated, so that the chain rule can find the gradients.
class Value:
    # Use less memory for each object
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        # The number itself, calculated in the forward pass
        self.data = data
        # Derivative of the loss with respect to this value, calculated in the backward pass
        self.grad = 0
        # The values that this value was calculated from
        self._children = children
        # Derivative of this value with respect to each of its children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        # Sort the values so that each value comes after its children
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        # Apply the chain rule from the loss back to the parameters
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# Number of neurons
n_neuron = 64
# Number of outgoing synapses of each neuron (n_synapse = n_neuron gives the full graph)
n_synapse = 16
# Number of layers, all layers use the same synapses and the same memory
n_layer = 2
# How much of the memory stays after each token (0 = no memory, 1 = no forgetting)
decay = 0.5
# Maximum number of tokens for each name (the longest name has 15 characters)
block_size = 16

# The graph is sparse: each neuron connects to only a few others, chosen at random before training.
# A synapse (j, i) goes from neuron j to neuron i.
synapses = [(j, i) for j in range(n_neuron) for i in random.sample(range(n_neuron), n_synapse)]

# These are the parameters that the model learns in training.
state_dict = {
    # Word token embedding, the first layer with shape [vocab_size, n_neuron].
    # It maps tokens to neuron activations.
    # Starts positive, because relu blocks learning for negative values.
    # The standard deviation of 0.08 comes from microgpt
    'wte': [[Value(abs(random.gauss(0, 0.08))) for _ in range(n_neuron)] for _ in range(vocab_size)],
    # Language model head, the last layer with shape [vocab_size, n_neuron].
    # It maps neuron activations to tokens.
    'lm_head': [[Value(random.gauss(0, 0.08)) for _ in range(n_neuron)] for _ in range(vocab_size)],

    # Gx, Gy and Gs are lists with one weight for each synapse:
    # the first weight belongs to the first synapse in the list `synapses`, the second weight to the second synapse, and so on.
    # In the paper, they are n x n matrices, with 0 where there is no synapse.
    # Gx determines for each synapse whether neuron j excites (> 0) or inhibits (< 0) neuron i.
    # Gx and Gy start with std 0.3, because with 0.08 many neurons become silent in the first training steps
    'Gx': [Value(random.gauss(0, 0.3)) for _ in synapses],
    # Gy does the same as Gx, but for signals that come from the memory
    'Gy': [Value(random.gauss(0, 0.3)) for _ in synapses],
    # Gs determines for each synapse how strongly it writes to the memory
    'Gs': [Value(1.0) for _ in synapses],
}
# Put all parameters into a single list
params = [p for name in ('wte', 'lm_head') for row in state_dict[name] for p in row]
params += [p for name in ('Gx', 'Gy', 'Gs') for p in state_dict[name]]
print(f"num params: {len(params)}")
print(f"num neurons: {n_neuron}, num synapses: {len(synapses)} of {n_neuron**2} possible")

# Multiply the matrix w by the vector x
def linear(w, x):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

# Change the raw scores from the model (logits) into probabilities
def softmax(logits):
    max_val = max(val.data for val in logits)
    # Subtract the largest score so that exp cannot overflow.
    # This does not change the probabilities
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

# Scale x so that the mean of its squares is 1, zeros stay zero
def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

# Active neurons send signals through their synapses, silent neurons do nothing
def propagate(weights, signal):
    out = [Value(0)] * n_neuron
    for (j, i), w in zip(synapses, weights):
        if signal[j].data > 0:
            out[i] = out[i] + w * signal[j]
    return out

# The model: calculate the logits for the next token from the current token and the memory
# sigma is the memory: one value for each synapse. X and Y are the activity of the neurons, always >= 0 and mostly 0
def bdh(token_id, sigma):
    Gx = state_dict['Gx']
    Gy = state_dict['Gy']
    Gs = state_dict['Gs']
    # The token activates some neurons
    Y = rmsnorm([w.relu() for w in state_dict['wte'][token_id]])
    # These neurons send signals to other neurons
    X = [x.relu() for x in propagate(Gx, Y)]
    # What this token adds to the memory
    new = [Value(0)] * len(synapses)

    for _ in range(n_layer):
        # 1) Read: this is attention, past tokens with an X similar to this X give back their Y
        A = propagate(sigma, X)
        # 2) Write: Hebbian learning, the synapse from j to i gets stronger if X[j] and Y[i] are active together
        for s, (j, i) in enumerate(synapses):
            if X[j].data > 0 and Y[i].data > 0:
                new[s] = new[s] + X[j] * Y[i] * Gs[s].relu()
        # 3) Select: the memory proposes neurons, but only neurons that are active in X can fire
        Y = rmsnorm([a.relu() * x for a, x in zip(propagate(Gy, rmsnorm(A)), X)])
        # 4) Send: the selected neurons activate more neurons
        X = [x + r.relu() for x, r in zip(X, propagate(Gx, Y))]

    # Only the next token sees the new memory, and old memories fade
    sigma = [(s + n) * decay for s, n in zip(sigma, new)]
    logits = linear(state_dict['lm_head'], rmsnorm(X))
    return logits, sigma, Y

# The Adam optimizer keeps two running averages for each parameter: of the gradient (m) and of its square (v)
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params)
v = [0.0] * len(params)

# Train on one name in each step
num_steps = 1000
for step in range(num_steps):

    # Change the name into tokens, with BOS at the start and at the end
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)

    # Forward pass: predict each next token, the memory is empty at the start of each name
    sigma = [Value(0)] * len(synapses)
    losses, n_active = [], 0
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits, sigma, Y = bdh(token_id, sigma)
        probs = softmax(logits)
        loss_t = -probs[target_id].log()
        losses.append(loss_t)
        n_active += sum(y.data > 0 for y in Y)
    # The loss is the average over all tokens of the name
    loss = (1 / n) * sum(losses)

    # Backward pass: calculate the gradients of the loss with respect to all parameters
    loss.backward()

    # Update the parameters with Adam, the learning rate decreases linearly to zero
    lr_t = learning_rate * (1 - step / num_steps)
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f} | active neurons {n_active / n / n_neuron:4.0%}", end='\r')

# Generate names: start with BOS, then use each predicted token as the next input until the model predicts BOS
# A low temperature gives more probable names, a high temperature gives more varied names
temperature = 0.5
print("\n--- generated names ---")
for sample_idx in range(20):
    sigma = [Value(0)] * len(synapses)
    token_id = BOS
    sample = []
    for pos_id in range(block_size):
        logits, sigma, _ = bdh(token_id, sigma)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
