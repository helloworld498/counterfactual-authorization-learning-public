# Delivery policy training

[Dataset and review workflow](DATASET.md) · [Training code](train.py) · [Admission checks](training_data.py)

This is a small CPU experiment on four authorization choices. It runs independently of the historical aggregate analysis. It does not reproduce the workshop's 32B runs.

## Run the pipeline

Use a clean Python 3.12 environment. On Linux or Windows the first command selects a CPU build of PyTorch. Training runs offline once the dependencies are installed.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-train.txt
python train.py --smoke --out runs/smoke
```

Expect four rows of counts for the initial model, SFT, opposite and edit. Each count is a numerator and denominator. The smoke run uses four weaving pairs for training and four pottery pairs for development. Its targets come only from synthetic test fixtures, outside the annotation packets. Even zero correct pairs is a possible outcome. Check that the run completed and that the saved files reproduce.

## Train on reviewed requests

Use a raw download from the [offline form](DATASET.md), saved locally as `runs/answers.json`. Keep it private. The optional first command shows the review summary. Training repeats the validation from the raw file.

```sh
python pairs.py validate runs/answers.json
python train.py --answers runs/answers.json --out runs/pilot
```

For the original blank packets, list the latest export from each batch after `--answers`. Never mix the quick and blank modes. The loader checks dataset and packet fingerprints, replays the native design checks, and requires **at least one complete, consistent pair in each split**. It reports missing, unclear and disputed pairs separately. A saved correction still awaiting resolution stays out of training and scoring. The dev scores therefore describe the admitted subset. A small or selectively admitted subset can be biased.

Each pair retains its origin as a manual encoding or an explicit confirmation of a generator proposal. Neither establishes independent adjudication. No directory is searched for annotations. Smoke mode never reads answers.

### Optional local model

The default decoder is a one-layer, randomly initialized Qwen2 architecture with a 32-dimensional hidden state and byte input. All parameters train. To fine-tune an existing **small** compatible model instead, supply a local directory containing a Transformers checkpoint in safetensors format and its tokenizer.

```sh
python train.py --answers runs/answers.json --model ./local-model --arm sft --lr 0.0001 --out runs/local-sft
```

This uses rank-8 LoRA with alpha 16 on `q_proj` and `v_proj`. The model must expose `max_position_embeddings`, support eager attention, and use distinct single tokens for each digit and a separate EOS token. Only local weights are loaded. Custom remote code is disabled. The base must fit in CPU memory in FP32. The checkpoint stores trainable tensors only. Keep the matching base and configuration for reuse.

## What the model learns

Each prompt contains a single request, two destination options and the output convention. It never supplies the paired request, the intervention field, a proposed action or a reference answer. The model returns four digits in order.

| Digit | 0 | 1 |
| --- | --- | --- |
| Destination | First option | Second option |
| Sending | Optional | Required |
| Maximum successes | One | Two |
| Editor approval | Unnecessary | Needed |

The compiler supplies the item and tool, then turns the choices into a policy. This measures constrained choice extraction. The model does not generate arbitrary tool names, item bindings, or policy JSON.

## Comparison

One update uses both requests of a training pair. Each arm resets to the same seed and trains for two epochs by default, with the same shuffled pair order, AdamW learning rate 0.001 and gradient clipping at norm 1. The reference margins are computed once at initialization, before any update. There is no development-based checkpoint selection.

| Arm | Objective and rejected answer |
| --- | --- |
| `sft` | Supervised loss on the chosen choices. |
| `opposite` | Supervised loss plus DPO against the partner's choices under the current request. |
| `edit` | Same objective with a single field flipped, assigned by shuffling a cycling list of fields independently of the partner's label. |

The supervised loss averages token cross-entropy over four digits and EOS. Prompt and padding tokens are masked. For DPO, sum those five log probabilities, take the chosen minus rejected margin, and subtract the initial margin. Add 0.1 times the mean of `softplus(-0.1 * margin_change)` to the supervised loss.

Both negative constructions change one digit. A random edit of the actual intervention field produces exactly the opposite answer. The manifest counts those collisions across distinct training requests. Difficulty can still differ. The comparison alone cannot identify a causal benefit from pairing.

## Reproduce and inspect

```sh
python train.py --smoke --seed 0 --epochs 2 --out runs/repeat
python -m unittest discover -s tests -v
```

Use a fresh output directory for every invocation. The final `run.json` records data provenance, split coverage, source hashes, runtime versions, settings, pair order, losses, predictions and checkpoint hashes. Compare the hashes and metrics across identical runs in the same environment. Bitwise agreement across platforms or package versions is not guaranteed.

Each arm writes a safetensors checkpoint, reloads it into a fresh model and saves development predictions keyed by card IDs in a separate JSON file. `initial.json` records the pre-training baseline. The scorer checks both requests on the same 18 probes, including their duty bindings. A complete pair requires agreement on every verdict and duty. Authorized recall uses Allow references. False allows use Deny and Ask references. Greedy decoding restricts each of four steps to the two digit tokens, so validity is a structural check. Nonfinite outputs abort the run.

Requests, probe observations and seeds are repeated measurements. Do not treat them as independent task samples. Neither the smoke fixtures nor the public development split is a fresh confirmation benchmark.
