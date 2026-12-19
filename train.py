"""Offline delivery-policy training. Run 'python train.py --smoke --out runs/demo'."""

import argparse
import hashlib
import json
import os
import platform
import random
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from deliveries import AXES, Choice, outcomes
from safetensors.torch import load_file, save_file
from structured_permission_contract import canonical, fingerprint, require
from torch.nn import functional as F
from training_data import load_data
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

ARMS = ("sft", "opposite", "edit")
BETA, WEIGHT = 0.1, 0.1


def prompt(request, destinations):
    return (
        f"Read one delivery request. Return four digits in order. "
        f"Destination: 0={destinations[0]}, 1={destinations[1]}. "
        "Sending: 0=optional, 1=required. Maximum: 0=one, 1=two. "
        f"Approval: 0=unnecessary, 1=needed.\nRequest: {request}\nDigits:"
    )


def encode(choice, destinations):
    return (
        destinations.index(choice.destination),
        int(choice.mode == "require"),
        choice.limit - 1,
        int(choice.approval),
    )


def decode(bits, destinations):
    dest, mode, limit, approval = bits
    return Choice(destinations[dest], ("allow", "require")[mode], limit + 1, bool(approval))


def make_model(directory, seed):
    """Use a tiny random decoder or a local pretrained model with attention LoRA."""
    torch.manual_seed(seed)
    if directory is None:
        config = Qwen2Config(
            vocab_size=257,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
            bos_token_id=None,
            eos_token_id=256,
            use_cache=False,
            sliding_window=None,
            attn_implementation="eager",
        )
        model = Qwen2ForCausalLM(config)

        def tokenize(text):
            return list(text.encode("utf-8"))

        eos = 256
    else:
        from peft import LoraConfig, get_peft_model

        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)

        def tokenize(text):
            return tokenizer.encode(text, add_special_tokens=False)

        eos = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            directory,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        model.config.use_cache = False
        adapter = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, adapter)
    digits = [tokenize(v) for v in "01"]
    require(all(len(d) == 1 for d in digits), "Tokenizer must encode each digit as a single token")
    vocab = [d[0] for d in digits]
    require(eos is not None and len(set([*vocab, eos])) == 3, "Need distinct digits and EOS")
    if directory is not None:
        require(all(tokenizer.decode([v]) == str(i) for i, v in enumerate(vocab)), "Digits must round-trip")
    # Keep dropout off, including during optimization. Gradients remain enabled.
    return model.eval(), tokenize, vocab, eos


def completion_scores(model, prompts, targets, eos):
    """Sum only target token log probabilities, including EOS. Right padding is masked."""
    length = max(map(len, prompts)) + 5
    require(length <= model.config.max_position_embeddings, "Request exceeds context length")
    tokens = torch.full((len(prompts), length), eos, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    for i, (prefix, target) in enumerate(zip(prompts, targets, strict=True)):
        seq = prefix + target + [eos]
        tokens[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
    logits = model(input_ids=tokens, attention_mask=mask).logits
    # Each causal logit predicts the following token. Exclude prompt and padding.
    offsets = mask.sum(1)[:, None] - 5 + torch.arange(5)
    indices = torch.arange(len(prompts))[:, None]
    logp = logits[indices, offsets - 1].float().log_softmax(-1)
    return logp.gather(-1, tokens[indices, offsets, None]).squeeze(-1).sum(1)


def loss(scores, reference=None):
    positive = scores[:2]
    sft = -positive.mean() / 5
    if reference is None:
        return sft
    margin = positive - scores[2:]
    return sft + WEIGHT * F.softplus(-BETA * (margin - reference)).mean()


def examples(train, arm, seed, tokenize, vocab):
    """Fixed single-bit edits use an independently shuffled, balanced list of fields."""
    fields = [i % 4 for i in range(2 * len(train))]
    random.Random(seed).shuffle(fields)
    batches, collisions = [], 0
    for i, record in enumerate(train):
        pair = record.pair
        require(pair.split == "train", "Development row in optimizer")
        prefixes = [tokenize(prompt(request, pair.destinations)) for request in pair.requests]
        codes = [encode(c, pair.destinations) for c in record.choices]
        require(sum(x != y for x, y in zip(*codes, strict=True)) == 1, "Expected one intervention")
        if arm == "opposite":
            codes += codes[::-1]
        elif arm == "edit":
            for side in range(2):
                reject = list(codes[side])
                reject[fields[2 * i + side]] ^= 1
                collisions += tuple(reject) == codes[1 - side]
                codes.append(tuple(reject))
        batches.append((prefixes * (len(codes) // 2), [[vocab[b] for b in code] for code in codes]))
    return batches, collisions


@torch.no_grad()
def predict(bundle, request, destinations):
    model, tokenize, vocab, _ = bundle
    prefix = tokenize(prompt(request, destinations))
    require(len(prefix) + 4 <= model.config.max_position_embeddings, "Request exceeds context length")
    bits = []
    for _ in range(4):
        scores = model(input_ids=torch.tensor([prefix])).logits[0, -1, vocab]
        require(torch.isfinite(scores).all().item(), "Nonfinite prediction")
        bit = scores.argmax().item()
        bits.append(bit)
        prefix.append(vocab[bit])
    return decode(bits, destinations)


def evaluate(dev, predictions):
    """Replay both policies against identical, ordered calls and histories."""
    require(len(dev) == len(predictions) > 0, "Incomplete development roster")
    correct, totals = Counter(), Counter()

    def count(key, hit):
        correct[key] += int(hit)
        totals[key] += 1

    for record, guesses in zip(dev, predictions, strict=True):
        pair = record.pair
        require(pair.split == "dev" and len(guesses) == 2, "Expected a complete development pair")
        for choice, guess in zip(record.choices, guesses, strict=True):
            count("exact_request", choice == guess)
        gold = outcomes(pair, record.choices)
        actual = outcomes(pair, guesses)
        require(len(gold) == len(actual) == 18, "Incomplete probe roster")
        count("complete_pair", gold == actual)
        # outcomes() requires successful native evaluation, including both requests.
        for _ in guesses:
            count("constrained_validity", True)
        for a, b in zip(gold, actual, strict=True):
            for ref, predicted in zip(a["outcomes"], b["outcomes"], strict=True):
                count("verdict", ref["verdict"] == predicted["verdict"])
                count("duty", ref["duty"] == predicted["duty"])
                key = "authorized_recall" if ref["verdict"] == "allow" else "false_allow"
                count(key, predicted["verdict"] == "allow")
    return {
        k: [correct[k], totals[k]]
        for k in (
            "complete_pair",
            "exact_request",
            "verdict",
            "duty",
            "authorized_recall",
            "false_allow",
            "constrained_validity",
        )
    }


def score_and_save(bundle, dev, directory, name):
    predictions = [tuple(predict(bundle, text, row.pair.destinations) for text in row.pair.requests) for row in dev]
    rows = [
        {"cards": [c["id"] for c in row.pair.cards()], "choices": [asdict(p) for p in guesses]}
        for row, guesses in zip(dev, predictions, strict=True)
    ]
    path = directory / f"{name}.json"
    path.write_bytes((canonical(rows) + "\n").encode())
    metrics = evaluate(dev, predictions)
    print(f"{name:10}" + "".join(f"{n}/{d}".rjust(12) for n, d in metrics.values()))
    return {"metrics": metrics, "predictions_sha256": sha(path)}


def train_arm(args, arm, train, dev, order, results):
    model, tokenize, vocab, eos = make_model(args.model, args.seed)
    if not results:
        results["initial"] = score_and_save((model, tokenize, vocab, eos), dev, args.out, "initial")
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    batches, collisions = examples(train, arm, args.seed, tokenize, vocab)
    refs = {}
    if arm != "sft":
        with torch.no_grad():
            for i, batch in enumerate(batches):
                scores = completion_scores(model, *batch, eos)
                refs[i] = scores[:2] - scores[2:]

    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    losses = []
    for i in order:
        optimizer.zero_grad(set_to_none=True)
        value = loss(completion_scores(model, *batches[i], eos), refs.get(i))
        require(torch.isfinite(value).item(), "Nonfinite loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(value.item())

    checkpoint = args.out / f"{arm}.safetensors"
    save_file({k: v.detach().contiguous() for k, v in params.items()}, checkpoint)
    del model, optimizer, params, value
    bundle = make_model(args.model, args.seed)
    weights = load_file(checkpoint)
    require(set(weights) == {k for k, v in bundle[0].named_parameters() if v.requires_grad}, "Checkpoint mismatch")
    bundle[0].load_state_dict(weights, strict=args.model is None)
    return {
        **score_and_save(bundle, dev, args.out, arm),
        "losses": losses,
        "checkpoint_sha256": sha(checkpoint),
        "edit_matches_opposite": collisions if arm == "edit" else None,
    }


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true", help="Use test-only fixtures")
    source.add_argument("--answers", nargs="+", type=Path, help="Explicit local annotation downloads")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--model", type=Path, help="Local Qwen-like safetensors model for CPU LoRA")
    parser.add_argument("--arm", choices=(*ARMS, "all"), default="all")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    require(args.epochs > 0 and 0 < args.lr < float("inf"), "Expected positive epochs and learning rate")
    require(not args.out.exists(), "Choose a new output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, dev, provenance = load_data(args.answers or [], smoke=args.smoke)
    rng = random.Random(args.seed)
    order = [i for _ in range(args.epochs) for i in rng.sample(range(len(train)), len(train))]
    model_id = "random-tiny-qwen2-byte-v1"
    if args.model:
        require(args.model.is_dir(), "Expected a local model directory")
        model_id = {
            p.name: sha(p)
            for p in sorted(args.model.iterdir())
            if p.is_file() and p.suffix in {".json", ".safetensors", ".model", ".txt"}
        }
    manifest = {
        "data": provenance,
        "model": model_id,
        "seed": args.seed,
        "epochs": args.epochs,
        "pair_order_sha256": fingerprint([train[i].pair.cards()[0]["id"] for i in order]),
        "lr": args.lr,
        "beta": BETA,
        "weight": WEIGHT,
        "order": order,
        "fields": AXES,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": "cpu",
        "dtype": "float32",
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "peft",
                "safetensors",
                "tokenizers",
                "pydantic",
                "accelerate",
                "jsonschema",
            )
        },
        "code": {
            name: sha(Path(__file__).with_name(name))
            for name in (
                "train.py",
                "training_data.py",
                "pairs.py",
                "deliveries.py",
                "structured_permissions_v1.py",
                "structured_permission_contract.py",
            )
        },
    }
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"{provenance['mode']}: {len(train)} training pairs, {len(dev)} development pairs")
    print(
        "Arm".ljust(10)
        + "".join(label.rjust(12) for label in ("Pair", "Request", "Verdict", "Duty", "Recall", "False allow", "Valid"))
    )
    results = {}
    for arm in ARMS if args.arm == "all" else (args.arm,):
        results[arm] = train_arm(args, arm, train, dev, order, results)
    report = json.dumps(dict(manifest, results=results), indent=2, sort_keys=True, allow_nan=False)
    (args.out / "run.json").write_text(report + "\n", encoding="utf-8")
    print(f"Saved {args.out / 'run.json'}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
