# DNA Enhancer Transformer

A small Karpathy-style Transformer adapted for genomic sequence classification.

Instead of predicting the next character in text, this project reads short DNA
sequences and predicts whether each sequence is a human enhancer or a negative
example from the `human_enhancers_cohn` Genomic Benchmarks dataset.

## What is inside

- `src/dna_enhancer_transformer/model.py` - a compact Transformer classifier
- `src/dna_enhancer_transformer/tokenizer.py` - DNA tokenization for `A/C/G/T/N`
- `src/dna_enhancer_transformer/data.py` - Genomic Benchmarks loading
- `src/dna_enhancer_transformer/train.py` - training and evaluation
- `src/dna_enhancer_transformer/predict.py` - command-line prediction
- `src/dna_enhancer_transformer/api.py` - FastAPI prediction server

## Setup

```bash
cd outputs/dna-enhancer-transformer
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Train

Before downloading the dataset, you can check that the model code runs:

```bash
python -m dna_enhancer_transformer.smoke_test
```

```bash
python -m dna_enhancer_transformer.train --epochs 5
```

The first run downloads `human_enhancers_cohn` through the
`genomic-benchmarks` package. Checkpoints are saved in `checkpoints/`.

CPU-friendly defaults are used. On a laptop, start with 3-5 epochs. For a
faster smoke test:

```bash
python -m dna_enhancer_transformer.train --epochs 1 --max-train-samples 1000 --max-test-samples 300
```

## Predict from the command line

```bash
python -m dna_enhancer_transformer.predict \
  --checkpoint checkpoints/best.pt \
  --sequence ACGTACGTACGTACGT
```

## Run the API

```bash
uvicorn dna_enhancer_transformer.api:app --host 127.0.0.1 --port 8000
```

Then call it:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sequence":"ACGTACGTACGTACGT"}'
```

Response shape:

```json
{
  "label": "enhancer",
  "probability": 0.83,
  "class_probabilities": {
    "negative": 0.17,
    "enhancer": 0.83
  }
}
```

## Train a generative DNA model

The classifier answers:

```text
Is this sequence an enhancer?
```

The generative model answers a different question:

```text
Given the DNA bases so far, what base probably comes next?
```

Train it like this:

```bash
python -m dna_enhancer_transformer.train_generative --epochs 5
```

For a fast first run:

```bash
python -m dna_enhancer_transformer.train_generative \
  --epochs 1 \
  --max-train-samples 1000 \
  --max-test-samples 300
```

That saves:

```text
checkpoints/generative_best.pt
```

Generate a DNA-like sequence:

```bash
python -m dna_enhancer_transformer.generate \
  --checkpoint checkpoints/generative_best.pt \
  --prompt ACGT \
  --length 200
```

Lower `--temperature`, such as `0.6`, makes output more conservative. Higher
temperature, such as `1.2`, makes output more random.

## Notes

This is intentionally educational rather than state-of-the-art. Stronger
genomic models often use k-mer tokenization, convolutional front ends,
bidirectional attention, or pretrained DNA foundation models. This version keeps
the spirit of the video model: small, readable, and built mostly from basic
PyTorch parts.
