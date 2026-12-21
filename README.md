# DNA Enhancer Transformer

A compact Transformer classifier for genomic DNA sequences. The model reads short nucleotide strings and predicts whether each sequence is a human enhancer or a negative example from the `human_enhancers_cohn` Genomic Benchmarks dataset.

This project adapts the core idea of a small character-level Transformer to biological sequence classification: DNA bases are tokenized as sequence inputs, passed through a PyTorch Transformer encoder, and evaluated with classification metrics such as accuracy, F1, and AUROC.

## Highlights

- PyTorch Transformer classifier built for DNA sequence inputs
- Tokenizer for `A`, `C`, `G`, `T`, and unknown `N` bases
- Reproducible data loading from the Genomic Benchmarks `human_enhancers_cohn` task
- Training loop with checkpointing and per-epoch JSON metrics
- Command-line prediction from a saved checkpoint
- FastAPI endpoint for serving enhancer predictions
- Optional generative model that learns next-base DNA sequence modeling

## Repository Structure

```text
dna-enhancer-transformer/
  src/dna_enhancer_transformer/
    api.py                 # FastAPI prediction server
    data.py                # Genomic Benchmarks dataset loading
    generate.py            # DNA sequence generation from a generative checkpoint
    model.py               # Transformer model definitions
    predict.py             # command-line enhancer prediction
    smoke_test.py          # quick model-forward-pass check
    tokenizer.py           # DNA tokenizer
    train.py               # classifier training and evaluation
    train_generative.py    # next-base generative training
  .env.example
  .gitignore
  pyproject.toml
  requirements.txt
  setup.py
```

## Setup

```bash
git clone https://github.com/RishiPandey19/dna-enhancer-transformer.git
cd dna-enhancer-transformer
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The first training run downloads the `human_enhancers_cohn` dataset through the `genomic-benchmarks` package.

## Quick Smoke Test

Before downloading the dataset, run a fast check that the tokenizer and model forward pass work:

```bash
python -m dna_enhancer_transformer.smoke_test
```

## Train The Classifier

```bash
python -m dna_enhancer_transformer.train --epochs 5 --data-dir data
```

CPU-friendly defaults are used. For a faster first run:

```bash
python -m dna_enhancer_transformer.train \
  --epochs 1 \
  --data-dir data \
  --max-train-samples 1000 \
  --max-test-samples 300
```

Training prints JSON metrics for every epoch:

```json
{
  "epoch": 1,
  "train": {
    "loss": 0.69,
    "accuracy": 0.54,
    "f1": 0.57,
    "auroc": 0.58
  },
  "test": {
    "loss": 0.68,
    "accuracy": 0.56,
    "f1": 0.59,
    "auroc": 0.60
  }
}
```

Checkpoints are saved in `checkpoints/`:

- `checkpoints/best.pt` uses the best validation AUROC seen during training.
- `checkpoints/last.pt` stores the final epoch state.

The example metrics above show the output format only. Final values depend on the training sample size, epoch count, hardware, and random initialization.

## Reproduce the overlapping 3-mer benchmark

Run from the project root with the virtual environment active:

```bash
python -m dna_enhancer_transformer.train \
  --tokenization overlapping --epochs 5 --seed 42 \
  --validation-fraction 0.2 --compare-baseline \
  --checkpoint-dir checkpoints/comparison-overlapping-full-5epochs
```

The Transformer receives one token per overlapping triplet: `ACGTA` becomes
`ACG`, `CGT`, `GTA`. Logistic regression receives counts for the 64
unambiguous triplets from the same input span. Both models use the same
16,674 training examples, 4,169 validation examples, and 6,948 benchmark test
examples. Validation AUROC selected the Transformer checkpoint from epoch 4.

| Model | Test accuracy | Test AUROC | Test F1 |
| --- | ---: | ---: | ---: |
| Overlapping 3-mer Transformer | 71.37% | 0.7860 | 0.7168 |
| 3-mer logistic regression | 70.71% | 0.7816 | 0.7026 |

This single-seed run gave the Transformer a 0.0044 AUROC lead. The
non-overlapping triplet Transformer scored 0.7621 test AUROC on the same split.
Earlier experiments also used this benchmark test split, so a fresh holdout
and repeated runs would be needed for a stronger generalization claim.
The command saves `best.pt` and `comparison.json` in the specified directory.

## Multi-seed external evaluation

Train on Cohn with seeds 42, 43, and 44, selecting each checkpoint by
Cohn validation AUROC. Score both models on the original Cohn test split
and the separate Ensembl test split.

```bash
curl -fL -o /tmp/genomegpt-ensembl-test.csv.gz \
  https://huggingface.co/datasets/genomic-benchmarks/genomic-benchmarks/resolve/main/v1/human_enhancers_ensembl/human_enhancers_ensembl_test.csv.gz

for seed in 42 43 44; do
  python -m dna_enhancer_transformer.train --tokenization overlapping \
    --epochs 5 --seed "$seed" --compare-baseline \
    --external-test /tmp/genomegpt-ensembl-test.csv.gz \
    --checkpoint-dir "checkpoints/ensembl-seed-$seed" || break
done
```

External evaluation removes exact full-sequence and reverse-complement
matches to either Cohn split and duplicate external sequences. Partial
sequence and genomic-coordinate overlaps are outside this check.
Ensembl uses different enhancer and negative-set definitions, so it
measures transfer across benchmarks. Each run writes its metrics to
`comparison.json` in its checkpoint directory.

| Seed | Cohn Transformer AUROC | Cohn logistic AUROC | Ensembl Transformer AUROC | Ensembl logistic AUROC |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 0.7860 | 0.7816 | 0.6879 | 0.6916 |
| 43 | 0.7845 | 0.7811 | 0.6828 | 0.6853 |
| 44 | 0.7875 | 0.7819 | 0.6849 | 0.6890 |
| Mean | 0.7860 | 0.7815 | 0.6852 | 0.6886 |

The external set retained 29,436 of 30,970 sequences after screening.
The Transformer led on Cohn in all three runs by a mean of 0.0045 AUROC.
Logistic regression led on Ensembl in all three runs by a mean of 0.0034 AUROC.
The Transformer's advantage on Cohn did not carry over to this external benchmark.

## Predict From The Command Line

```bash
python -m dna_enhancer_transformer.predict \
  --checkpoint checkpoints/comparison-overlapping-full-5epochs/best.pt \
  --sequence ACGTACGTACGTACGT
```

Example response:

```python
{
  'label': 'enhancer',
  'probability': 0.83,
  'class_probabilities': {
    'negative': 0.17,
    'enhancer': 0.83
  }
}
```

## Run The API

```bash
DNA_CHECKPOINT=checkpoints/comparison-overlapping-full-5epochs/best.pt \
  python -m uvicorn dna_enhancer_transformer.api:app --host 127.0.0.1 --port 8000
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

## Train A Generative DNA Model

The classifier answers whether a full sequence looks like an enhancer. The generative model answers a different sequence-modeling question: given the DNA bases so far, what base is likely to come next?

Train it like this:

```bash
python -m dna_enhancer_transformer.train_generative --epochs 5 --data-dir data
```

For a fast first run:

```bash
python -m dna_enhancer_transformer.train_generative \
  --epochs 1 \
  --data-dir data \
  --max-train-samples 1000 \
  --max-test-samples 300
```

That saves `checkpoints/generative_best.pt`.

Generate a DNA-like sequence:

```bash
python -m dna_enhancer_transformer.generate \
  --checkpoint checkpoints/generative_best.pt \
  --prompt ACGT \
  --length 200
```

Lower `--temperature`, such as `0.6`, makes output more conservative. Higher temperature, such as `1.2`, makes output more random.

## Scope And Limitations

This is a readable educational implementation, not a state-of-the-art genomics model. Stronger genomic models often use k-mer tokenization, convolutional front ends, bidirectional attention, larger pretraining corpora, or DNA foundation-model embeddings. This repository keeps the model small enough to inspect and train locally while still showing the full ML workflow from data loading to serving.
