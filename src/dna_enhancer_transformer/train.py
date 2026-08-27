from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn

from .data import LABEL_NAMES, make_dataloaders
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
            "tokenizer_config": {"max_length": tokenizer.max_length},
            "label_names": LABEL_NAMES,
            "metrics": metrics,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    device = choose_device()
    tokenizer = DNATokenizer(max_length=args.max_length)
    train_loader, test_loader = make_dataloaders(
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
    )

    model = DNAEnhancerTransformer(
        vocab_size=tokenizer.vocab_size,
        max_length=args.max_length,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_id=tokenizer.pad_id,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auroc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        test_metrics = run_epoch(model, test_loader, criterion, device)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train": train_metrics,
                    "test": test_metrics,
                },
                indent=2,
            )
        )

        score = test_metrics.get("auroc", test_metrics["accuracy"])
        if score > best_auroc:
            best_auroc = score
            save_checkpoint(args.checkpoint_dir / "best.pt", model, tokenizer, test_metrics)

    save_checkpoint(args.checkpoint_dir / "last.pt", model, tokenizer, test_metrics)
    print(f"Saved best checkpoint to {args.checkpoint_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
