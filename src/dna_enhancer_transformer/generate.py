from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import DNALanguageModel
from .tokenizer import DNATokenizer


def load_model(checkpoint_path: str | Path, device: torch.device | None = None) -> tuple[DNALanguageModel, DNATokenizer]:
    device = device or torch.device("cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    tokenizer = DNATokenizer(**checkpoint["tokenizer_config"])
    model = DNALanguageModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer


def clean_prompt(prompt: str) -> str:
    cleaned = "".join(base for base in prompt.upper() if base in {"A", "C", "G", "T", "N"})
    return cleaned or "A"


@torch.no_grad()
def generate_sequence(
    checkpoint_path: str | Path,
    prompt: str = "A",
    length: int = 200,
    temperature: float = 0.9,
    top_k: int | None = 5,
    device: torch.device | None = None,
) -> str:
    device = device or torch.device("cpu")
    model, tokenizer = load_model(checkpoint_path, device=device)
    prompt = clean_prompt(prompt)
    input_ids = tokenizer.encode_bases(prompt, len(prompt)).unsqueeze(0).to(device)
    generated = model.generate(
        input_ids,
        max_new_tokens=max(length - len(prompt), 0),
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode_bases(generated[0])[:length]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DNA-like sequence from a causal model.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/generative_best.pt"))
    parser.add_argument("--prompt", type=str, default="A")
    parser.add_argument("--length", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    print(
        generate_sequence(
            args.checkpoint,
            prompt=args.prompt,
            length=args.length,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    )


if __name__ == "__main__":
    main()
