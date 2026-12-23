import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.model import CharacterLanguageModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate text with a trained character-level checkpoint."
    )
    parser.add_argument("prompt", nargs="?", default=None)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "training" / "checkpoint_transformer.pt",
    )
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    return parser.parse_args()


@torch.inference_mode()
def generate(
    model: CharacterLanguageModel,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    prompt: str,
    block_size: int,
    max_tokens: int,
    temperature: float,
    device: torch.device,
) -> str:
    unknown_characters = set(prompt) - set(char_to_id)
    if unknown_characters:
        known_example = next(iter(char_to_id))
        prompt = "".join(
            character if character in char_to_id else known_example
            for character in prompt
        )

    input_ids = torch.tensor(
        [[char_to_id[character] for character in prompt[-block_size:]]],
        dtype=torch.long,
        device=device,
    )
    generated = prompt

    for _ in range(max_tokens):
        logits = model(input_ids)[:, -1, :] / max(temperature, 1e-8)
        probabilities = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probabilities, num_samples=1).item()
        next_character = id_to_char[next_id]
        generated += next_character

        input_ids = torch.cat(
            (
                input_ids,
                torch.tensor([[next_id]], dtype=torch.long, device=device),
            ),
            dim=1,
        )
        if input_ids.shape[1] > block_size:
            input_ids = input_ids[:, -block_size:]

    return generated


def main() -> int:
    args = parse_args()
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be at least 1")
    if args.temperature < 0:
        raise ValueError("--temperature cannot be negative")
    if not args.checkpoint.exists():
        print(
            f"[!] Checkpoint not found: {args.checkpoint}\n"
            "Train with your chosen epoch count first, for example:\n"
            "python training/train.py --epochs 20",
            file=sys.stderr,
        )
        return 1

    while not args.prompt or not args.prompt.strip():
        try:
            args.prompt = input("Starting prompt: ").strip()
        except EOFError:
            return 0

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    char_to_id = checkpoint["char_to_id"]
    id_to_char = {
        int(index): character for index, character in checkpoint["id_to_char"].items()
    }
    block_size = int(checkpoint["block_size"])
    embed_dim = int(checkpoint["embed_dim"])
    num_heads = int(checkpoint["num_heads"])
    num_layers = int(checkpoint["num_layers"])
    vocab_size = len(char_to_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharacterLanguageModel(
        vocab_size,
        block_size,
        embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(
        generate(
            model=model,
            char_to_id=char_to_id,
            id_to_char=id_to_char,
            prompt=args.prompt,
            block_size=block_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            device=device,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
