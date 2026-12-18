from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .tokenizer import DNATokenizer


LABEL_NAMES = ["negative", "enhancer"]
DATASET_NAME = "human_enhancers_cohn"


@dataclass(frozen=True)
class Example:
    sequence: str
    label: int


class SequenceDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        tokenizer: DNATokenizer,
        max_samples: int | None = None,
    ) -> None:
        if max_samples is not None:
            examples = limit_examples_by_class(examples, max_samples)
        self.examples = examples
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        example = self.examples[idx]
        input_ids, attention_mask = self.tokenizer.encode(example.sequence)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(example.label, dtype=torch.long),
        }


class CausalSequenceDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        tokenizer: DNATokenizer,
        block_size: int,
        only_label: int | None = 1,
        max_samples: int | None = None,
    ) -> None:
        if only_label is not None:
            examples = [example for example in examples if example.label == only_label]
        if max_samples is not None:
            examples = examples[:max_samples]
        self.examples = examples
        self.tokenizer = tokenizer
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tokens = self.tokenizer.encode_bases(self.examples[idx].sequence, self.block_size + 1)
        input_ids = tokens[:-1]
        target_ids = tokens[1:].clone()
        target_ids[target_ids == self.tokenizer.pad_id] = -100
        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
        }


def limit_examples_by_class(examples: list[Example], max_samples: int) -> list[Example]:
    """Keep quick runs label-balanced even when files are grouped by class."""
    if max_samples >= len(examples):
        return examples

    by_label: dict[int, list[Example]] = {}
    for example in examples:
        by_label.setdefault(example.label, []).append(example)

    if len(by_label) < 2:
        return examples[:max_samples]

    labels = sorted(by_label)
    base_count = max_samples // len(labels)
    remainder = max_samples % len(labels)

    limited: list[Example] = []
    for idx, label in enumerate(labels):
        take = base_count + (1 if idx < remainder else 0)
        limited.extend(by_label[label][:take])

    return limited


def _read_examples_from_downloaded_dataset(dataset_dir: Path, split: str) -> list[Example]:
    split_dir = dataset_dir / split
    examples: list[Example] = []

    class_dirs = {
        "negative": 0,
        "positive": 1,
        "enhancer": 1,
    }
    for class_name, label in class_dirs.items():
        class_dir = split_dir / class_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.is_file():
                examples.append(Example(sequence=path.read_text().strip(), label=label))

    if not examples:
        raise RuntimeError(f"No examples found in {split_dir}")
    return examples


def load_examples(split: str, data_dir: str | Path | None = None) -> list[Example]:
    root = Path(data_dir).expanduser() if data_dir else Path.home() / ".genomic_benchmarks"
    cached = root / DATASET_NAME
    if all((cached / name).is_dir() for name in ("train", "test")):
        return _read_examples_from_downloaded_dataset(cached, split)

    try:
        from genomic_benchmarks.loc2seq import download_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies first: pip install -r requirements.txt"
        ) from exc

    try:
        dataset_dir = download_dataset(DATASET_NAME, version=0, dest_path=root)
    except TypeError:
        dataset_dir = download_dataset(DATASET_NAME, version=0)
    return _read_examples_from_downloaded_dataset(Path(dataset_dir), split)


def make_dataloaders(
    tokenizer: DNATokenizer,
    batch_size: int,
    data_dir: str | Path | None = None,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = SequenceDataset(
        load_examples("train", data_dir=data_dir),
        tokenizer,
        max_samples=max_train_samples,
    )
    test_dataset = SequenceDataset(
        load_examples("test", data_dir=data_dir),
        tokenizer,
        max_samples=max_test_samples,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def make_causal_dataloaders(
    tokenizer: DNATokenizer,
    batch_size: int,
    block_size: int,
    data_dir: str | Path | None = None,
    only_label: int | None = 1,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = CausalSequenceDataset(
        load_examples("train", data_dir=data_dir),
        tokenizer,
        block_size=block_size,
        only_label=only_label,
        max_samples=max_train_samples,
    )
    test_dataset = CausalSequenceDataset(
        load_examples("test", data_dir=data_dir),
        tokenizer,
        block_size=block_size,
        only_label=only_label,
        max_samples=max_test_samples,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
