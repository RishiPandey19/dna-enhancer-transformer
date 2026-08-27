from __future__ import annotations

import torch

from .model import DNAEnhancerTransformer
from .tokenizer import DNATokenizer


def main() -> None:
    tokenizer = DNATokenizer(max_length=64)
    model = DNAEnhancerTransformer(
        vocab_size=tokenizer.vocab_size,
        max_length=tokenizer.max_length,
        embed_dim=32,
        num_heads=4,
        num_layers=2,
        pad_id=tokenizer.pad_id,
    )
    input_ids, attention_mask = tokenizer.encode("ACGTNACGT")
    with torch.no_grad():
        logits = model(input_ids.unsqueeze(0), attention_mask.unsqueeze(0))
    assert logits.shape == (1, 2), logits.shape
    print("Smoke test passed. Logits shape:", tuple(logits.shape))


if __name__ == "__main__":
    main()
