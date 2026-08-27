from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from .data import make_causal_dataloaders
from .model import DNALanguageModel
from .tokenizer import DNATokenizer
from .train import choose_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a causal DNA language model.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128)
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
    parser.add_argument(
        "--train-on",
        choices=["enhancers", "all"],
        default="enhancers",
        help="Use enhancer sequences only, or all positive/negative sequences.",
    )
    return parser.parse_args()


def run_epoch(
    model: DNALanguageModel,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_tokens = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        token_count = target_ids.ne(-100).sum().item()
        total_loss += loss.item() * token_count
        total_tokens += token_count

    avg_loss = total_loss / max(total_tokens, 1)
    return {
        "loss": avg_loss,
        "perplexity": math.exp(avg_loss) if avg_loss < 20 else float("inf"),
    }


def save_checkpoint(
    path: Path,
    model: DNALanguageModel,
    tokenizer: DNATokenizer,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.config,
            "tokenizer_config": {"max_length": tokenizer.max_length},
            "metrics": metrics,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    device = choose_device()
    tokenizer = DNATokenizer(max_length=args.block_size + 1)
    only_label = 1 if args.train_on == "enhancers" else None
    train_loader, test_loader = make_causal_dataloaders(
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        block_size=args.block_size,
        data_dir=args.data_dir,
        only_label=only_label,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
    )

    model = DNALanguageModel(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_id=tokenizer.pad_id,
    ).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        test_metrics = run_epoch(model, test_loader, criterion, device)
        print(json.dumps({"epoch": epoch, "train": train_metrics, "test": test_metrics}, indent=2))

        if test_metrics["loss"] < best_loss:
            best_loss = test_metrics["loss"]
            save_checkpoint(args.checkpoint_dir / "generative_best.pt", model, tokenizer, test_metrics)

    save_checkpoint(args.checkpoint_dir / "generative_last.pt", model, tokenizer, test_metrics)
    print(f"Saved best generative checkpoint to {args.checkpoint_dir / 'generative_best.pt'}")


if __name__ == "__main__":
    main()
