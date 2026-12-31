# microbdh: microgpt for bdh

A minimal implementation of the graph form of BDH (Eq. 6 of [the original paper](https://arxiv.org/abs/2509.26507)), with a few random synapses for each neuron and RMSNorm added so it trains well. The paper's experiments use BDH-GPU, a low-rank version that scales to far more neurons. This is for understanding the mechanism, not for reproducing those results.

The model, the training, and the sampling are in one file, [`microbdh.py`](microbdh.py), which has no dependencies. All parts that are not BDH come from [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) by Andrej Karpathy.

## Run

```bash
python microbdh.py
```

The script downloads a list of names, trains on 1,000 of them in one to two minutes, and then generates 20 names:

```
num params: 6528
num neurons: 64, num synapses: 1024 of 4096 possible
step 1000 / 1000 | loss 2.3322 | active neurons  14%
--- generated names ---
sample  1: shaylon
sample  2: alana
sample  3: kalan
sample  4: miora
```

## How it works

BDH is a graph. The nodes are neurons, and the edges are synapses. Each synapse goes from one neuron `j` to one neuron `i`, and it has:

- **Three weights, `Gx`, `Gy`, and `Gs`.** Training changes them. They stay the same from name to name.
- **One memory value, `sigma`.** The model changes it while it reads. It starts at zero for each name.

`X` and `Y` hold the activity of the neurons. The values are never negative, and most of them are zero. Neurons with a zero value send nothing.

For each token, the token first activates some neurons (`Y`), and these neurons send signals to others (`X`). Then each layer does four steps:

| Step | Code | Eq. 6 |
|---|---|---|
| **Read** the memory | `A = propagate(sigma, X)` | $`\sigma_{t-1} \times x_{t,l}`$ |
| **Write** to the memory | `new[j, i] += X[j] * Y[i] * relu(Gs[j, i])` | $`(y_{t,l-1} \times x_{t,l}^T) \odot G_s`$ |
| **Select** neurons | `Y = rmsnorm(relu(propagate(Gy, rmsnorm(A))) * X)` | $`y_{t,l} = (G_y \times \sigma_{t-1} \times x_{t,l})_+ \odot x_{t,l}`$ |
| **Send** signals | `X = X + relu(propagate(Gx, Y))` | $`x_{t,l+1} = x_{t,l} + (G_x \times y_{t,l})_+`$ |

The symbols in the formulas, here and in the rest of this file:

- $`\times`$ is matrix multiplication. In the code, `propagate(sigma, X)` calculates $`\sigma \times x`$ synapse by synapse.
- $`\cdot`$ is the dot product of two vectors.
- $`\odot`$ multiplies element by element.
- $`(\ldots)_+`$ is `relu`: it replaces negative values with zero.
- $`t`$ is the position of the token, and $`l`$ is the layer.

Two operations are in the code but not in Eq. 6. `rmsnorm` keeps the activity at a constant scale. The `relu` on `Gs` makes sure that a write never makes the memory negative.

`new` starts at zero for each token. After the last layer, `sigma = (sigma + new) * decay`. Thus a token reads only what earlier tokens wrote.

The write step is Hebbian learning: a synapse gets stronger when the neurons at its two ends are active together.

### The read step is attention

Suppose that all neurons are connected, that there is one layer, and that $`G_s = 1`$. Let $`x_s`$ and $`y_s`$ be the `X` and `Y` of token $`s`$. Each token adds one matrix to the memory, and this matrix fades with each later token. Thus the memory that token $`t`$ reads is a sum over all earlier tokens:

```math
\sigma_{t-1} = \sum_{s < t} \text{decay}^{\,t-s} \; (y_s \times x_s^T)
```

The read step multiplies this memory by $`x_t`$. In each term, $`x_s^T \times x_t`$ is a single number, the dot product $`x_s \cdot x_t`$:

```math
\sigma_{t-1} \times x_t = \sum_{s < t} \underbrace{\text{decay}^{\,t-s}}_{\text{how recent}} \; \underbrace{(x_s \cdot x_t)}_{\text{how similar}} \; \underbrace{y_s}_{\text{value}}
```

Thus each earlier token gives back its $`y_s`$, and it counts more if it is recent and similar to the current token. This is attention without softmax: $`x_t`$ is the query, $`x_s`$ is the key, and $`y_s`$ is the value. With sparse synapses, each neuron `i` sees only the part of `X` that its synapses carry.

### From microgpt to microbdh

| microgpt | microbdh |
|---|---|
| a list of keys and values that grows with each token | `sigma`, which has a fixed size |
| query, key, and value from three weight matrices | query and key are `X`, value is `Y` |
| softmax | no softmax |
| position embedding `wpe` | `decay`: recent tokens count more |
| MLP | signals between neurons, through `Gx` and `Gy` |

### The connection to BDH-GPU

BDH-GPU uses the same steps, but it does not store the synapses:

- $`G_x = D_x \times E`$ and $`G_y = D_y \times E`$, where $`E`$, $`D_x`$, and $`D_y`$ are small matrices. All neurons are connected, but the weights are low-rank.
- BDH-GPU sets $`G_s = 1`$ for all pairs. Here, each synapse learns its own `Gs`.
- Because $`G_s = 1`$, BDH-GPU can store a smaller matrix in place of $`\sigma`$. Without its normalization, this matrix is exactly $`E \times \sigma`$.

## Differences from the paper

- **Sparse graph:** each neuron gets 16 random synapses, and they do not change. In the paper, training would also select the edges. Set `n_synapse = n_neuron` for the full graph.
- **One set of synapses:** `Gx`, `Gy`, `Gs`, and `sigma` use the same connections. In the paper, `Gx`, `Gy`, and `Gs` can each have their own graph, and `sigma` uses the graph of `Gs`.
- **One memory:** all layers use the same `sigma`. In Eq. 6, each layer has its own. The paper says that one memory "does not fundamentally change the operation".
- **Signed weights:** one signed weight replaces the separate excitatory and inhibitory weights. The calculation is the same.
- **`rmsnorm`:** Eq. 6 has no normalization. `rmsnorm` is also not a local rule, because it needs the activity of all neurons.
- **Decay:** `sigma` fades by a constant factor. The code in the paper uses RoPE.
- **Token input:** tokens enter through `Y`, so that the first layer has something to write. In Table 1 of the paper, they enter through `X`.
- **Write rule:** Table 1 and Eq. 6 of the paper disagree on the direction of the write and on the order of write and decay. This code follows Eq. 6.

## Results

Loss on 1,000 names that the models did not see in training (mean of 8 seeds, with the lowest and highest in brackets):

| Model | 1,000 steps | 4,000 steps |
|---|---|---|
| microgpt | 2.381 [2.375, 2.389] | 2.301 [2.295, 2.307] |
| **microbdh** | 2.384 [2.370, 2.404] | 2.313 [2.308, 2.323] |
| microbdh without memory (`decay = 0`) | 2.530 [2.528, 2.532] | 2.497 [2.494, 2.500] |
| microbdh without `rmsnorm` | 2.464 [2.444, 2.501] | 2.355 [2.328, 2.408] |
| counts of letter pairs in all 30,881 training names | 2.463 | 2.463 |

- **The memory is useful:** without it, microbdh is worse than the counts of letter pairs.
- **Few neurons are active:** after 1,000 steps, 26% to 42% of `X` and 12% to 19% of `Y` are active, depending on the layer.
- **The keys overlap:** the `X` of a token and the `X` of the token before it have a cosine similarity of 0.54 in layer 1 and 0.72 in layer 2. Attention can select one past token only if the keys are different, so a large overlap makes the read step less selective.

## Checks

The checks need PyTorch, which [uv](https://docs.astral.sh/uv/) installs automatically:

```bash
uv run checks/gradients.py
```

```bash
uv run checks/compare.py
```

- `gradients.py` compares `microbdh.py` with a calculation by hand, and with a separate matrix version of Eq. 6. The loss and all gradients agree to about 1e-15.
- `compare.py` makes the results table. Add `4000` to the command for the longer training.
