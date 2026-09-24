# FedSAIL — Anonymous Core Implementation

This repository contains the mathematical building blocks of **Federated
Subspace-Guided Action-Informed Learning (FedSAIL)** and the federated LoRA
baseline operations used in the accompanying manuscript.

It is a **core-algorithm release**, not an end-to-end experiment reproduction
package. It deliberately contains no training entry points, experiment
hyperparameters, model or dataset presets, data partitions, launch scripts,
results, checkpoints, or shared-message ablation implementations. Rank,
scaling, shrinkage, aggregation weights, stabilizers, mixing weights and
selection thresholds are explicit caller arguments; no experiment settings
are supplied as defaults.

## Contents

| Module | Scope |
|---|---|
| `fedsail/core.py` | Compact action spectra, PSD consensus, local residual penalty, projector Dice |
| `fedsail/moments.py` | Masked uncentered second moments and identity shrinkage |
| `fedsail/selection.py` | Pooled raw-Dice layer scores and a frozen threshold mask |
| `fedsail/baselines.py` | LoRA, FFA-LoRA, FedSA-LoRA and fixed-mixture FedDPA-style operations |
| `fedsail/communication.py` | Logical spectral, mask and parameter payload sizes |
| `tests/` | Small synthetic mathematical and API checks, not training recipes |

## Installation and checks

```bash
python -m pip install -e ".[test]"
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider
```

The algorithm library depends only on PyTorch. Tests run on CPU, without
downloading models or data. No experiment is launched by importing the package.

## FedSAIL primitives

For local factors `A` and `B`, a frozen input-moment square root `Sigma_sqrt`,
and an explicitly chosen update scale `c`, define

\[
G=cBA\Sigma^{1/2},\qquad
C=((cB)^\top(cB))^{1/2}A\Sigma^{1/2}.
\]

`spectral_message` computes the leading right singular basis of `C` and its
squared singular values. Since `C.T @ C == G.T @ G`, this avoids constructing
the full action matrix. Only the input-aware action message is implemented.
The scale is explicit because the mathematical convention for the update and
the forward adapter multiplier need not be the same.

`aggregate_subspaces` forms the top eigenspace of a weighted sum of
trace-normalized PSD messages using a concatenated thin factor. It does not
average signed basis vectors. Uploads are detached from autograd, and the
server returns a basis, rather than a dense ambient projector.

`action_residual_penalty` returns the differentiable squared residual

\[
\|cBA\Sigma^{1/2}(I-VV^\top)\|_F^2.
\]

The caller combines this with task loss as `task_loss + beta / 2 * penalty`,
using a frozen moment bank and detached consensus. Adapter factors, task
heads, optimizers and update schedules remain the caller's responsibility.
No rank sweep or training configuration is included.

`uncentered_second_moment` estimates `E[h h.T]`, **without subtracting the
mean**. Masking determines which input positions contribute. Shrinkage and
the PSD square root are separate operations so a caller can use distinct
moment banks for selection and guidance.

Zero-energy messages do not identify an action direction. Server aggregation
rejects an all-zero effective collection; callers should not treat an arbitrary
SVD null-space basis as meaningful similarity evidence. If a requested rank
exceeds the available thin-SVD dimension, the returned basis is truncated to
that dimension, bounded by adapter rank and input dimension. Tied eigenvalues
can leave the corresponding basis nonunique.

## Layer selection

`pooled_dice_snapshots` accepts leading action directions with axes

```text
[snapshots, layers, clients, projections, token regimes, features]
```

and an explicit list of client pairs. Within each snapshot and layer it averages
raw rank-one projector Dice equally over the supplied pairs, projections and
token regimes. `fixed_layer_mask` then takes the temporal median and applies
`score >= threshold`.

This is the raw-Dice pooling rule used in the manuscript's different-domain,
different-task layer-selection study. It applies no chance correction,
minimum-over-projections rule, contiguity constraint, fixed layer count or
automatic threshold adjustment. An empty mask stays empty. After selection,
the caller freezes the mask and shares only its selected layers; other layers
remain locally trainable. The sum of selected-layer penalties is not rescaled
by the number of selected layers.

Selection directions must be derived from nonzero action spectra and the
intended token-regime moments. The supplied snapshot window is selected by
the caller, not by this library. Selection moments and the separately frozen
guidance moments must not be silently interchanged.

## Baseline operations and scope

- **LoRA:** average both adapter factors independently; keep task heads private.
  This is not full-model FedAvg or averaging the products `B @ A`.
- **FedSA-LoRA:** average `A`; retain client-specific `B` and task heads.
- **FFA-LoRA:** freeze `A` and average `B`. Canonical shared-`A` use additionally
  requires identical initial `A` across clients. Independently initialized,
  frozen `A` corresponds to an initialization stress test, not that canonical
  setting. The library never silently synchronizes `A`.
- **FedDPA-style:** train the global adapter, aggregate and broadcast its
  factors, then train the private local adapter with the global branch frozen.
  The included helper implements the fixed mixture of **projection residuals**
  used in the experiments, not a mixture of final logits or canonical
  instance-dependent inference. The pretrained projection is added once.

Aggregation accepts caller-supplied weights and PEFT-style adapter names.
Parameter selection and phase switching are separate from optimization; these
helpers are not complete training pipelines or unmodified upstream packages.

## Communication accounting

`spectral_exchange_bytes` counts an uploaded basis, its eigenvalues and one
count, plus each delivery of a downloaded consensus basis. Dimensions,
message counts and byte widths are explicit inputs. Selector uploads are
counted separately using their own number of snapshot/regime messages.
`mask_delivery_bytes` accounts for a bit-packed layer mask, and
`parameter_exchange_bytes` counts the baseline tensors actually shared.

These are logical payloads. They exclude transport headers, serialization,
initial backbone distribution, checkpoints, optimizer state and evaluation;
they do not imply a measured network throughput or wall-clock saving.

## Anonymous review boundary

The release has no author list, affiliation, contact address, personal URL,
server address or inherited experiment history. No hosted repository is
configured. Use an anonymous hosting identity or the review venue's anonymous
code service when publishing: publishing through a personal account can reveal
ownership even if every source file is anonymous.
