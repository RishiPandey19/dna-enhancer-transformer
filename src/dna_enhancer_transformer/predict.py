from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import DNAEnhancerTransformer
from .tokenizer import DNATokenizer


def load_model(checkpoint_path: str | Path, device: torch.device | None = None) -> tuple[DNAEnhancerTransformer, DNATokenizer, list[str]]:
    device = device or torch.device("cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    tokenizer = DNATokenizer(**checkpoint["tokenizer_config"])
    model = DNAEnhancerTransformer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer, checkpoint.get("label_names", ["negative", "enhancer"])


@torch.no_grad()
def predict_sequence(
    sequence: str,
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> dict[str, object]:
    device = device or torch.device("cpu")
    model, tokenizer, label_names = load_model(checkpoint_path, device=device)
    input_ids, attention_mask = tokenizer.encode(sequence)
    logits = model(input_ids.unsqueeze(0).to(device), attention_mask.unsqueeze(0).to(device))
    probs = logits.softmax(dim=-1).squeeze(0).cpu()
    predicted_idx = int(probs.argmax().item())
    return {
        "label": label_names[predicted_idx],
        "probability": float(probs[predicted_idx].item()),
        "class_probabilities": {
            label_names[idx]: float(prob.item()) for idx, prob in enumerate(probs)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict enhancer probability for one DNA sequence.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence", type=str, required=True)
    args = parser.parse_args()
    result = predict_sequence(args.sequence, args.checkpoint)
    print(result)


if __name__ == "__main__":
    main()
