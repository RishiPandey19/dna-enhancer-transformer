from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import torch


@dataclass(frozen=True)
class DNATokenizer:
    """Character tokenizer for short DNA sequences."""

    max_length: int = 500

    pad_token: str = "<PAD>"
    cls_token: str = "<CLS>"
    unk_token: str = "N"
    triplets: bool = False
    overlapping: bool = False

    def __post_init__(self) -> None:
        if self.triplets:
            tokens = (self.pad_token, self.cls_token, self.unk_token, *(
                "".join(bases) for bases in product("ACGT", repeat=3)
            ))
            vocab = {token: idx for idx, token in enumerate(tokens)}
        else:
            vocab = {
                self.pad_token: 0,
                self.cls_token: 1,
                "A": 2,
                "C": 3,
                "G": 4,
                "T": 5,
                self.unk_token: 6,
            }
        object.__setattr__(self, "vocab", vocab)
        object.__setattr__(self, "id_to_token", {idx: tok for tok, idx in vocab.items()})

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self.vocab[self.pad_token]

    @property
    def cls_id(self) -> int:
        return self.vocab[self.cls_token]

    def encode(self, sequence: str) -> tuple[torch.Tensor, torch.Tensor]:
        cleaned = sequence.upper().strip()
        usable_length = max(self.max_length - 1, 0)
        token_ids = [self.cls_id]
        if self.triplets:
            cleaned = cleaned[:usable_length]
            stride = 1 if self.overlapping else 3
            tokens = (cleaned[i:i + 3] for i in range(0, len(cleaned) - 2, stride))
            output_length = 1 + len(range(0, usable_length - 2, stride))
        else:
            tokens = cleaned[:usable_length]
            output_length = self.max_length
        token_ids.extend(self.vocab.get(token, self.vocab[self.unk_token]) for token in tokens)

        attention_mask = [1] * len(token_ids)
        padding_needed = output_length - len(token_ids)
        if padding_needed > 0:
            token_ids.extend([self.pad_id] * padding_needed)
            attention_mask.extend([0] * padding_needed)

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.bool),
        )

    def encode_bases(self, sequence: str, length: int | None = None) -> torch.Tensor:
        cleaned = sequence.upper().strip()
        max_len = length or self.max_length
        token_ids = [self.vocab.get(base, self.vocab[self.unk_token]) for base in cleaned[:max_len]]
        padding_needed = max_len - len(token_ids)
        if padding_needed > 0:
            token_ids.extend([self.pad_id] * padding_needed)
        return torch.tensor(token_ids, dtype=torch.long)

    def decode_bases(self, token_ids: list[int] | torch.Tensor) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        skip = {self.pad_id, self.cls_id}
        return "".join(self.id_to_token.get(idx, "N") for idx in token_ids if idx not in skip)
