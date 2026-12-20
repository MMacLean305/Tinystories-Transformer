"""Train on streamed TinyStories text or run a small offline smoke test."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import torch

from model import ModelConfig, Transformer


def chunks(stories, tokenizer, size):
    """Pack consecutive stories into full, non-overlapping token windows."""
    pending = []
    for row in stories:
        pending.extend(tokenizer.encode(row["text"], add_special_tokens=False))
        while len(pending) >= size:
            yield pending[:size]
            pending = pending[size:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--smoke", action="store_true", help="Use random IDs offline")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (2 if args.smoke else 100)
    if steps < 1:
        parser.error("--steps must be positive")
    folder = args.output or Path("runs/smoke" if args.smoke else "runs/tinystories")
    folder.mkdir(exist_ok=True, parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    config = ModelConfig(48, 3, 2, 64, 128 if args.smoke else 50257)
    batch_size = 8
    if not args.smoke:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        stories = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        stream = chunks(stories, tokenizer, config.context_length)

    model = Transformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    with (folder / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "loss", "gradient_norm_before_clipping"])
        for step in range(1, steps + 1):
            if args.smoke:
                batch = torch.randint(config.vocab_size, (batch_size, config.context_length))
            else:
                batch = torch.tensor([next(stream) for _ in range(batch_size)])
            optimizer.zero_grad()
            loss = model.get_loss_on_batch(batch.to(device))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            writer.writerow([step, loss.item(), norm.item()])
            print(f"Step {step}/{steps}  loss {loss.item():.4f}  norm {norm.item():.4f}")

    torch.save({"config": asdict(config), "weights": model.state_dict()}, folder / "model.pt")
    if not args.smoke:
        model.eval()
        prompt = tokenizer.encode("Once upon a time", return_tensors="pt").to(device)
        print(tokenizer.decode(model.generate(prompt, 24)[0].tolist()))


if __name__ == "__main__":
    main()
