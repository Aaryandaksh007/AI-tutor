import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "samplellm"))

from dataset_loader import TinyStoriesCharDataset
from training.model import CharacterLanguageModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small character-level language model."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "tinystories" / "tinystories.jsonl",
    )
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "training" / "checkpoint_transformer.pt",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.block_size < 2:
        raise ValueError("--block-size must be at least 2")
    if args.num_heads < 1:
        raise ValueError("--num-heads must be at least 1")
    if args.embed_dim % args.num_heads != 0:
        raise ValueError("--embed-dim must be divisible by --num-heads")
    if args.num_layers < 1:
        raise ValueError("--num-layers must be at least 1")

    dataset = TinyStoriesCharDataset(args.dataset, args.block_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharacterLanguageModel(
        vocab_size=dataset.vocab_size,
        block_size=args.block_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = nn.CrossEntropyLoss()

    print(
        f"Training on {device} | characters: {len(dataset.text)} "
        f"| vocab: {dataset.vocab_size} | examples: {len(dataset)}"
    )

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch_number, (input_ids, targets) in enumerate(loader, start=1):
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            logits = model(input_ids)
            loss = loss_function(
                logits.reshape(-1, dataset.vocab_size),
                targets.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if batch_number % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{args.epochs} "
                    f"| batch {batch_number}/{len(loader)} "
                    f"| loss {loss.item():.4f}"
                )

        average_loss = total_loss / len(loader)
        print(f"Epoch {epoch + 1} average loss: {average_loss:.4f}")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "char_to_id": dataset.char_to_id,
            "id_to_char": dataset.id_to_char,
            "block_size": args.block_size,
            "embed_dim": args.embed_dim,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
        },
        args.checkpoint,
    )
    print(f"Saved checkpoint to {args.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
