from __future__ import annotations

import argparse
import csv
import gzip
import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from .data import Example, LABEL_NAMES, SequenceDataset, limit_examples_by_class, load_examples
from .model import DNAEnhancerTransformer
from .tokenizer import DNATokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DNA enhancer Transformer classifier.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=500)
    parser.add_argument("--embed-dim", type=int, default=96)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-baseline", action="store_true")
    parser.add_argument("--external-test", type=Path, help="Gzipped benchmark CSV with seq and label columns.")
    parser.add_argument("--tokenization", choices=("triplet", "overlapping", "character"), default="triplet")
    return parser.parse_args()


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    all_labels: list[int] = []
    all_predictions: list[int] = []
    all_positive_probs: list[float] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        probs = logits.softmax(dim=-1)
        predictions = probs.argmax(dim=-1)
        total_loss += loss.item() * input_ids.size(0)
        all_labels.extend(labels.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())
        all_positive_probs.extend(probs[:, 1].detach().cpu().tolist())

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "f1": f1_score(all_labels, all_predictions),
    }
    try:
        metrics["auroc"] = roc_auc_score(all_labels, all_positive_probs)
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics


def save_checkpoint(
    path: Path,
    model: DNAEnhancerTransformer,
    tokenizer: DNATokenizer,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.config,
            "tokenizer_config": {
                "max_length": tokenizer.max_length,
                "triplets": tokenizer.triplets,
                "overlapping": tokenizer.overlapping,
            },
            "label_names": LABEL_NAMES,
            "metrics": metrics,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or not 0 < args.validation_fraction < 1:
        raise SystemExit("Use at least one epoch and a validation fraction between 0 and 1.")
    torch.manual_seed(args.seed)
    device = choose_device()
    tokenizer = DNATokenizer(
        max_length=args.max_length,
        triplets=args.tokenization != "character",
        overlapping=args.tokenization == "overlapping",
    )
    pool = load_examples("train", data_dir=args.data_dir)
    if args.max_train_samples is not None:
        pool = limit_examples_by_class(pool, args.max_train_samples)
    train, validation = train_test_split(
        pool, test_size=args.validation_fraction, random_state=args.seed,
        stratify=[example.label for example in pool],
    )

    def loader(examples, shuffle=False):
        return torch.utils.data.DataLoader(
            SequenceDataset(examples, tokenizer), batch_size=args.batch_size, shuffle=shuffle,
        )

    train_loader = loader(train, shuffle=True)
    validation_loader = loader(validation)
    model = DNAEnhancerTransformer(
        vocab_size=tokenizer.vocab_size,
        max_length=tokenizer.encode("")[0].numel(),
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_id=tokenizer.pad_id,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auroc = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        validation_metrics = run_epoch(model, validation_loader, criterion, device)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train": train_metrics,
                    "validation": validation_metrics,
                },
                indent=2,
            ),
            flush=True,
        )

        score = validation_metrics["auroc"]
        if score > best_auroc:
            best_auroc = score
            best_epoch = epoch
            best_validation = validation_metrics
            best_state = deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("Validation AUROC is undefined. Use a split containing both classes.")
    save_checkpoint(args.checkpoint_dir / "last.pt", model, tokenizer, validation_metrics)
    model.load_state_dict(best_state)
    test = load_examples("test", data_dir=args.data_dir)
    if args.max_test_samples is not None:
        test = limit_examples_by_class(test, args.max_test_samples)
    test_metrics = run_epoch(model, loader(test), criterion, device)
    save_checkpoint(args.checkpoint_dir / "best.pt", model, tokenizer, test_metrics)
    report = {
        "seed": args.seed,
        "tokenization": args.tokenization,
        "samples": {"train": len(train), "validation": len(validation), "test": len(test)},
        "best_epoch": best_epoch,
        "transformer": {"validation": best_validation, "test": test_metrics},
    }
    external = {}
    if args.external_test:
        if args.max_train_samples is not None or args.max_test_samples is not None:
            parser_message = "External evaluation requires uncapped Cohn splits for overlap screening."
            raise ValueError(parser_message)
        holdout, removed = load_external_test(args.external_test, pool + test)
        external["external_test"] = holdout
        report["external_samples"] = {"retained": len(holdout), "removed": removed}
        report["transformer"]["external_test"] = run_epoch(model, loader(holdout), criterion, device)
    if args.compare_baseline:
        report["3mer_logistic_regression"] = compare_baseline(
            train, validation, test, args.max_length - 1, external,
        )
    print(json.dumps(report, indent=2), flush=True)
    (args.checkpoint_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


def load_external_test(path, reference):
    complement = str.maketrans("ACGT", "TGCA")

    def canonical(sequence):
        return min(sequence, sequence.translate(complement)[::-1])

    seen = {canonical(example.sequence.strip().upper()) for example in reference}
    examples = []
    removed = 0
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            sequence = row["seq"].strip().upper()
            key = canonical(sequence)
            if key in seen:
                removed += 1
                continue
            seen.add(key)
            examples.append(Example(sequence, int(row["label"])))
    return examples, removed


def compare_baseline(train, validation, test, max_bases, external=None):
    def kmers(sequence):
        sequence = sequence.strip().upper()[:max_bases]
        return (sequence[i:i + 3] for i in range(len(sequence) - 2))

    vocabulary = ["".join(bases) for bases in product("ACGT", repeat=3)]
    vectorizer = CountVectorizer(analyzer=kmers, vocabulary=vocabulary, lowercase=False)
    model = LogisticRegression(max_iter=1000)
    model.fit(vectorizer.fit_transform(item.sequence for item in train), [item.label for item in train])
    results = {}
    evaluations = {"validation": validation, "test": test, **(external or {})}
    for name, examples in evaluations.items():
        features = vectorizer.transform(item.sequence for item in examples)
        labels = [item.label for item in examples]
        predictions = model.predict(features)
        results[name] = {
            "accuracy": accuracy_score(labels, predictions),
            "f1": f1_score(labels, predictions, zero_division=0),
            "auroc": roc_auc_score(labels, model.predict_proba(features)[:, 1]),
        }
    return results


if __name__ == "__main__":
    main()
