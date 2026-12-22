<h1 align="center">FedSAIL</h1>

<p align="center">
  <strong>What Should Federated LoRA Share?<br>FedSAIL via Input-aware Subspace Alignment</strong>
</p>

<p align="center">
  Junye Du · Long Feng · Shuaida He<br>
  School of Computing and Data Science, The University of Hong Kong<br>
  <strong>ICLR 2027</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.32485">arXiv preprint</a> ·
  <a href="#how-fedsail-works">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#citation">Citation</a>
</p>

**What can clients share when their adapters see different inputs?** FedSAIL
keeps both LoRA factors on each client. Clients share the input directions
along which their adapters have the greatest effect. The server combines
these directions into a common subspace that guides local training.

![LoRA shares both factors, FedSA-LoRA shares A, and FedSAIL keeps both factors local and shares the dominant right subspace of the input-weighted update.](assets/fedsail.png)

*Figure 1. Orange marks the shared object. Each FedSAIL client weights its
adapter update by the second moment of its own layer inputs.*

On personalized GLUE, FedSAIL reached **89.33%** mean validation accuracy
across three levels of label skew. With rank-8 local adapters and one shared
direction, it exchanged **0.4949 GiB per run**, an **88.74%** reduction
relative to FedSA-LoRA.

This repository contains the **PyTorch implementation of the core algorithm**,
baseline aggregation utilities and CPU tests. The [example](#one-guided-round)
runs with synthetic inputs. The benchmark tables below report the ICLR
camera-ready results. Training pipelines, data partitions and checkpoints
are outside the scope of this release.

## How FedSAIL works

FedSAIL stands for *Federated Subspace-Guided Action-Informed Learning*.
For a layer with input $h$, client $k$ learns a low-rank update
$B_k A_k$. Two clients can have very different factors and still change
their outputs along similar input directions. The **action matrix** measures
the update in the context of the inputs the layer actually receives.

```math
\Sigma_k = \mathbb{E}_k[h h^\top], \qquad
G_k = B_k A_k \Sigma_k^{1/2}, \qquad
\lVert G_k \rVert_F^2 = \mathbb{E}_k\lVert B_k A_k h \rVert_2^2.
```

1. **Calibrate locally.** Estimate the uncentered second moment from valid input positions, apply shrinkage toward a scaled identity, and freeze its square root. Warm up the adapters on the local task.
2. **Upload a spectrum.** Each client sends the top $s$ right singular vectors of $G_k$, their squared singular values, and the calibration token count. A compact factor with the same right Gram matrix avoids constructing $G_k$ explicitly.
3. **Compute consensus.** The server trace-normalizes each spectral summary, weights it by the client's token count and returns the leading basis $V$ of the combined operator. A sign flip of a singular vector leaves its contribution unchanged.
4. **Update locally.** Each client minimizes its task loss plus a soft penalty on action outside the shared subspace.

```math
\mathcal{L}_k = \mathcal{L}_{\mathrm{task},k}
+ \frac{\beta}{2}\left\lVert G_k(I - VV^\top)\right\rVert_F^2.
```

The shared rank $s$ controls the size of the message. The local rank
$r$ controls adapter capacity. A client can share one direction and still
learn a rank-8 update, including components outside that direction.

<details>
<summary><strong>Why use the input distribution?</strong> Evidence from RoBERTa-base on RTE</summary>

![Layerwise projector Dice for the A row space, B column space and dominant action direction under common and independent initialization.](assets/rte-agreement.png)

At step 200 with independent initialization and Dirichlet α = 0.5, the
mean projector Dice was **0.011** for the rank-8 row space of A and
**0.810** for the leading right direction of G. The panels compare common
and independent initialization across 12 layers. Higher Dice indicates
closer subspace alignment.

</details>

## Results

### Personalized GLUE

Each task uses RoBERTa-large and three clients. Smaller Dirichlet α means
stronger label skew. The table reports **mean validation accuracy (%) ± sample SD** after 500 rounds. For each seed (123, 124, 125), we first average
RTE, SST-2, QNLI, MNLI-m, MNLI-mm and QQP. Both MNLI splits count separately.

| Method | α = 0.5 | α = 0.75 | α = 1.0 |
| --- | ---: | ---: | ---: |
| Local-LoRA | 88.07 ± 1.93 | 87.08 ± 0.06 | 87.45 ± 0.79 |
| FedAvg-LoRA | 88.62 ± 1.14 | 88.19 ± 0.54 | 88.73 ± 1.00 |
| FedIT | 88.99 ± 1.68 | 88.53 ± 0.30 | 88.13 ± 1.13 |
| FLoRA | 85.38 ± 1.62 | 83.88 ± 0.41 | 85.33 ± 1.39 |
| FFA-LoRA | 84.42 ± 1.17 | 83.22 ± 0.96 | 85.14 ± 1.92 |
| FedSA-LoRA | 89.40 ± 1.34 | 88.63 ± 0.13 | 88.81 ± 1.06 |
| FedDPA-LoRA | 88.97 ± 1.33 | 88.09 ± 0.27 | 88.66 ± 1.11 |
| FedRot-LoRA | 89.11 ± 0.80 | 88.56 ± 0.46 | 89.07 ± 0.63 |
| LoRA-FAIR | 86.07 ± 3.57 | 84.67 ± 6.69 | 85.57 ± 6.26 |
| **FedSAIL** | **89.69 ± 1.28** | **88.77 ± 0.56** | **89.52 ± 1.14** |

<details>
<summary><strong>FedSAIL by evaluation split</strong> · mean ± sample SD (%)</summary>

| Split | α = 0.5 | α = 0.75 | α = 1.0 |
| --- | ---: | ---: | ---: |
| RTE | 80.87 ± 7.50 | 77.26 ± 5.05 | 81.95 ± 3.61 |
| SST-2 | 96.37 ± 1.17 | 95.64 ± 0.20 | 96.25 ± 1.10 |
| QNLI | 93.06 ± 0.57 | 93.23 ± 0.61 | 93.28 ± 0.41 |
| MNLI-m | 88.98 ± 1.54 | 88.61 ± 1.53 | 88.40 ± 1.40 |
| MNLI-mm | 89.07 ± 1.75 | 88.84 ± 1.60 | 88.52 ± 1.35 |
| QQP | 89.80 ± 5.39 | 89.05 ± 4.69 | 88.72 ± 2.11 |

</details>

<details>
<summary><strong>Training settings and initialization</strong></summary>

| Setting | Main GLUE experiment |
|---|---|
| Adapted modules | Query and value projections in all 24 layers |
| LoRA | Local rank 8, LoRA α = 16, dropout 0.05 |
| Optimizer | SGD, learning rate 0.005, mixed precision |
| Local training | 10 steps per phase per round, batch size 128, maximum length 128 |
| Calibration | First 128 training examples per client, shrinkage 0.05, frozen before round 1 |
| FedSAIL | 50 local warmup rounds, 450 guided rounds, shared rank 1, β = 1, all layers |
| Evaluation | Personalized validation every 25 rounds, client-local classification heads |

FedSAIL initializes A independently and B at zero. FFA-LoRA and FedSA-LoRA
start with a common A in this comparison. FFA-LoRA freezes A, while
FedSA-LoRA trains and shares it. FedDPA-LoRA uses separate global and local
phases with 10 steps each. All methods use the same train and validation
indices for each task, α and seed.

</details>

### Communication

These totals count uploads and downloads across three clients and 48
adapted modules per run. Each module has input width 1,024. Each scalar
and each count occupies four bytes.

| Method | Rounds with exchange | Bytes per module per client per exchange | GiB per run |
|---|---:|---:|---:|
| Local-LoRA | 0 | 0 | 0 |
| FedAvg-LoRA / FedIT | 500 | 131,072 | 8.7891 |
| FedDPA-LoRA (global branch) | 500 | 131,072 | 8.7891 |
| FFA-LoRA / FedSA-LoRA | 500 | 65,536 | 4.3945 |
| **FedSAIL** | **450** | **8,200** | **0.4949** |

For each FedSAIL module, the client uploads 1,024 basis entries, one
eigenvalue and one count, then downloads 1,024 basis entries. This gives
4,104 bytes up and 4,096 bytes down. Over a full run, the payload falls by
**88.74%** against single-factor sharing and **94.37%** against two-factor
sharing. These are logical payloads. They exclude protocol headers,
serialization and initial model distribution.

<details>
<summary><strong>Reproduce the byte count</strong></summary>

```python
from fedsail.communication import spectral_exchange_bytes

deliveries = 3 * 48 * 450  # clients × adapted modules × guided rounds
cost = spectral_exchange_bytes(
    input_dimension=1024, shared_rank=1,
    uploads=deliveries, downloads=deliveries,
    value_bytes=4, count_bytes=4,
)
print(f"{cost['total']:,} bytes = {cost['total'] / 2**30:.4f} GiB")
# 531,360,000 bytes = 0.4949 GiB
```

</details>

### Larger federations

With 30% participation, each round samples 3, 6 or 30 clients. The table
averages the best validation accuracy (%) for QNLI, SST-2, MNLI-m and
MNLI-mm, evaluated every 25 rounds over 1,000 rounds. This experiment uses
**one seed (123)**, independent initialization and Dirichlet α = 0.75.

| Method | 10 clients | 20 clients | 100 clients |
| --- | ---: | ---: | ---: |
| Local-LoRA | 88.75 | 87.54 | 87.55 |
| FFA-LoRA | 90.56 | 89.96 | 88.88 |
| FedSA-LoRA | 91.74 | 90.51 | 88.30 |
| **FedSAIL** | **92.24** | **91.93** | **90.14** |

### Reasoning and code generation

| Method | GSM8K · Qwen2.5-3B | HumanEval · Qwen2.5-3B | HumanEval · Llama-3.2-3B |
|---|---:|---:|---:|
| Base | 68.31 | 40.51 | 27.85 |
| FedAvg-LoRA | 68.51 ± 1.54 | 41.14 | 26.58 |
| FedSA-LoRA | 68.01 ± 0.69 | 39.24 | 27.85 |
| **FedSAIL** | **69.42 ± 0.09** | **41.77** | **28.48** |

- **GSM8K** measures exact match (%) of the final numerical answer. We split training data across five IID clients and report mean ± sample SD over seeds for adapted models.
- **HumanEval** reports the pass rate (%) on a **158-task subset** in a single run. Each of the six CodeSearchNet clients trains on one programming language. We evaluate the Python client's adapter. Base denotes the pretrained model without fine-tuning.

### Layer selection across domains and tasks

Eight clients train on IMDb, Amazon, QQP and QNLI in the different-domain,
different-task (DDDT) experiment. The selector measures agreement during
warmup and fixes the set of shared layers at round 32. All layers continue
to train locally. We report held-out accuracy at round 64 across three
seeds, including selector traffic in the communication totals.

| FedSAIL variant | Accuracy (%) | Total MiB | Traffic saved |
|---|---:|---:|---:|
| All layers | 90.033 ± 0.225 | 96.094 | — |
| Threshold τ = 0.6 | **90.133 ± 0.038** | 77.589 | 19.26% |
| Threshold τ = 0.7 | 89.908 ± 0.800 | **58.904** | **38.70%** |

At τ = 0.6, all three seeds kept the last six layers local. Raising τ to
0.7 saved 38.70% of total traffic. Mean accuracy fell by 0.125 percentage
points compared with sharing all layers.

<details>
<summary><strong>How the layer mask is computed</strong></summary>

Pass a tensor of leading action directions with shape
`[snapshots, layers, clients, projections, token_regimes, features]`
to `pooled_dice_snapshots` along with the client pairs. Each snapshot
averages squared inner products across four pairs, two projections
(query and value) and three token regimes (instruction, content and
decision). The selector uses unshrunk calibration moments, separate
from the moments used for guidance.

`fixed_layer_mask` takes the median score across rounds 24, 28 and 32
and selects layers with scores at least τ. An empty mask leaves every
layer local. The caller freezes this mask for the remaining rounds.

</details>

### What drives the GLUE results?

<details>
<summary><strong>Local regularization and cross-client sharing</strong></summary>

The overall score averages the six-split means across all three α values.
Each shared variant uses a rank-1 message and applies the penalty to the
same representation that it shares.

| Variant | Guide | Overall accuracy (%) |
|---|---|---:|
| Local-LoRA | No penalty | 87.53 |
| Local-G | Client's own action direction | 89.08 |
| Subspace-A | Consensus on A | 88.33 |
| Subspace-Δ | Consensus on BA | 87.13 |
| **FedSAIL** | **Consensus on the input-weighted action** | **89.33** |

Local action regularization accounts for most of the gain. Cross-client
consensus adds 0.25 percentage points on average over Local-G. The two
methods tie at 88.77% for α = 0.75.

</details>

<details>
<summary><strong>Local rank, shared rank and communication</strong></summary>

The last three columns show six-split GLUE validation accuracy (%) as mean ± sample SD. Parameter counts cover LoRA weights per client.

| Local rank | Shared rank | Params (M) | GiB | α = 0.5 | α = 0.75 | α = 1.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 0.786 | 0.4949 | 89.69 ± 1.28 | 88.77 ± 0.56 | 89.52 ± 1.14 |
| 8 | 2 | 0.786 | 0.9895 | 89.83 ± 1.08 | 88.87 ± 0.49 | 89.65 ± 0.98 |
| 8 | 4 | 0.786 | 1.9787 | 89.91 ± 1.48 | 89.15 ± 0.18 | 89.47 ± 1.03 |
| 2 | 1 | 0.197 | 0.4949 | 88.74 ± 1.43 | 87.92 ± 0.55 | 88.65 ± 1.41 |
| 4 | 1 | 0.393 | 0.4949 | 89.21 ± 1.51 | 88.24 ± 0.81 | 89.10 ± 1.09 |
| 16 | 1 | 1.573 | 0.4949 | 89.84 ± 1.43 | 89.22 ± 0.29 | 89.61 ± 0.95 |

Increasing local rank from 2 to 16 at shared rank 1 keeps communication
at 0.4949 GiB. At local rank 8, raising the shared rank from 1 to 4
roughly quadruples the payload.

</details>

## Quick start

Use Python 3.10 or newer in a fresh environment. PyTorch is the only
runtime dependency. The tests use synthetic tensors and run on CPU
without a model or dataset download.

```bash
git clone https://github.com/EnkiDoctor/FedSAIL.git
cd FedSAIL
python -m pip install -e ".[test]"
python -m pytest -q
```

### One guided round

This example simulates three clients and one adapted projection. Random
nonzero factors stand in for adapters after warmup. The server computes a
consensus, then the first client differentiates its guidance term.

```python
import torch
import fedsail as fs

torch.manual_seed(123)
counts = [24, 32, 40]  # valid calibration tokens on each client
clients, messages = [], []
scale = 2.0

for n in counts:
    h = torch.randn(n, 16)
    moment = fs.uncentered_second_moment(h, mask=None)
    root = fs.symmetric_psd_sqrt(fs.shrink_second_moment(moment, shrinkage=0.05))
    A = torch.randn(8, 16, requires_grad=True)
    B = torch.randn(12, 8, requires_grad=True)
    clients.append((A, B, root))
    messages.append(fs.spectral_message(A, B, root, rank=1, scaling=scale))

# Server receives spectral messages and counts. Each client retains A, B and root.
V = fs.aggregate_subspaces(messages, weights=counts, rank=1, epsilon=1e-8)

# On one client, check that gradients reach both factors.
A, B, root = clients[0]
penalty = fs.action_residual_penalty(A, B, root, V, scaling=scale)
beta = 1.0
(0.5 * beta * penalty).backward()
assert V.shape == (16, 1) and not V.requires_grad
assert A.grad is not None and B.grad is not None
print("Consensus shape:", tuple(V.shape))  # (16, 1)
```

In training, sum the penalties for the participating modules and call
`backward()` on `task_loss + 0.5 * beta * penalty_sum`. Keep the consensus
and moments fixed during local optimization. Recompute the spectral
messages before the next guided round.

**Implementation notes**

- **Scaling.** The equations use the unscaled product $BA$. In the code, `scaling=c` applies the multiplier to the update. This multiplies the squared penalty by $c^2$. The example uses $c=16/8=2$.
- **Masking.** For padded sequences, supply a boolean mask matching the input shape without its final feature dimension. Weight batch moments by valid-token counts before applying shrinkage.
- **Zero energy.** At initialization, an all-zero B has no meaningful action direction. Start guidance after local warmup. The server rejects a collection with negligible effective energy.
- **Privacy.** Factors, raw inputs and moments stay local. Spectral summaries can reveal similarities between client distributions. FedSAIL alone provides no formal privacy guarantee.

## Repository guide

| File | What to look for |
|---|---|
| [`moments.py`](fedsail/moments.py) | Masked second moments and shrinkage |
| [`core.py`](fedsail/core.py) | Compact SVD, spectral consensus, residual penalty and projector Dice |
| [`selection.py`](fedsail/selection.py) | Warmup agreement scores and the fixed layer mask |
| [`communication.py`](fedsail/communication.py) | Spectral messages, bit-packed masks and parameter payloads |
| [`baselines.py`](fedsail/baselines.py) | Factor averaging, FedSA-LoRA, FFA-LoRA and fixed-mixture FedDPA-style operations |
| [`tests/`](tests/) | Dense reference checks, reparameterization invariance, gradients, layer selection and payload arithmetic |

The baseline helpers accept PEFT-style parameter names and caller-supplied
weights. Use equal weights with `aggregate_lora` for uniform FedAvg-LoRA.
For FFA-LoRA, initialize the same A on every client and freeze it before
training. The FedDPA helper mixes projection residuals with a fixed weight.
The caller manages optimizer state, local steps and communication.

## Citation

```bibtex
@inproceedings{du2027fedsail,
  title     = {What Should Federated {LoRA} Share? {FedSAIL} via Input-aware Subspace Alignment},
  author    = {Du, Junye and Feng, Long and He, Shuaida},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
