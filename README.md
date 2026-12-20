# TinyStories Transformer

A 4.88 million parameter decoder-only language model implemented in PyTorch. The project explores how a Transformer learns to predict the next token, from the attention mask to greedy text generation.

## What I implemented

This project grew out of an NLP course at the University of Florida. The course supplied the model scaffold, activation function, data loader and training loop. I implemented the feed-forward pass, multi-head causal attention, residual decoder blocks, full model forward pass, greedy decoding and next-token loss.

Start with [CausalAttention in model.py](model.py). Each of three heads gets 16 features per token. The code computes scaled query-key scores, masks future positions before softmax and combines the values. The [causality test](test_model.py) changes the end of a sequence and checks that earlier predictions stay the same.

## Original experiment

![Training loss falls from about 10.8 to 8.5 over 100 batches. The gradient norm peaks near 1.5 early in training.](results/training.png)

Training cross-entropy fell from approximately **10.8 to 8.5** over 100 optimizer steps on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Each batch contained eight 64-token chunks. Shifting each chunk by one produced 63 prediction targets, for **50,400 next-token predictions** across the run.

The plot comes from the original notebook. Gradient norms were measured before clipping. The run shows the model learning on training batches. It included no held-out evaluation, so generation quality and generalization remain open questions.

| Setting | Value |
| --- | --- |
| Decoder | 2 pre-layer normalization blocks, 3 heads each |
| Embeddings | 48 dimensions, learned positions, 64-token context |
| Feed-forward layer | 48 → 192 → 48 with GELU |
| Vocabulary | GPT-2 tokenizer, 50,257 tokens |
| Trainable parameters | 4,884,384 with separate input and output weights |
| Optimizer | AdamW, learning rate 0.0003, gradient norm limit 1.0 |

## Run locally

Use Python 3.11 or 3.12. From the repository root, create a virtual environment and run the offline checks.

~~~sh
python -m venv .venv
~~~

On Windows PowerShell run `.\.venv\Scripts\Activate.ps1`. On macOS or Linux run `source .venv/bin/activate`.

~~~sh
python -m pip install torch
python -m unittest -v
python train.py --smoke
~~~

Smoke mode uses random token IDs and a smaller vocabulary for two optimizer steps. It checks the training pipeline offline.

### Train on TinyStories

~~~sh
python -m pip install -r requirements.txt
python train.py --steps 100
~~~

The script streams stories from Hugging Face, uses the GPT-2 tokenizer with randomly initialized model weights, and selects CUDA when available or CPU otherwise. It saves metrics and weights to `runs/tinystories/` and prints a greedy continuation of “Once upon a time”. Use `--output runs/experiment2` to keep another run separate.

The original trained weights are unavailable. New runs use the same model dimensions and training settings, but the notebook consumed random numbers during earlier checks, so the curves can differ.
