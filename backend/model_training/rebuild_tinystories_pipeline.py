import argparse
import json
import random
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets" / "tinystories" / "processed"
TOKENIZED_DIR = DATASET_DIR / "tokenized"
TOKENIZER_DIR = BASE_DIR / "tokenizer" / "tinystories_bpe_v1"

END_OF_STORY = "<|endoftext|>"
VOCAB_SIZE = 8_000
MIN_FREQUENCY = 2
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
TRAIN_RATIO = 0.90
VALIDATION_RATIO = 0.05
TEST_RATIO = 0.05
DEFAULT_SEED = 42


def read_stories(source_path: Path) -> list[str]:
    text = source_path.read_text(encoding="utf-8-sig")
    if END_OF_STORY not in text:
        raise ValueError(f"No {END_OF_STORY!r} story separators found in {source_path}.")

    stories = [story.strip() for story in text.split(END_OF_STORY) if story.strip()]
    if not stories:
        raise ValueError(f"No non-empty stories found in {source_path}.")
    return stories


def split_stories(stories: list[str], seed: int) -> dict[str, list[dict[str, object]]]:
    indices = list(range(len(stories)))
    random.Random(seed).shuffle(indices)

    train_end = int(len(indices) * TRAIN_RATIO)
    validation_end = train_end + int(len(indices) * VALIDATION_RATIO)
    split_indices = {
        "train": sorted(indices[:train_end]),
        "validation": sorted(indices[train_end:validation_end]),
        "test": sorted(indices[validation_end:]),
    }

    return {
        split: [{"id": index, "text": stories[index]} for index in record_indices]
        for split, record_indices in split_indices.items()
    }


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as destination:
        for record in records:
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")


def train_tokenizer(training_records: list[dict[str, object]]) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(
        (str(record["text"]) for record in training_records),
        trainer=trainer,
        length=len(training_records),
    )

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    if bos_id is None or eos_id is None:
        raise RuntimeError("The tokenizer trainer did not create BOS/EOS tokens.")

    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        special_tokens=[("[BOS]", bos_id), ("[EOS]", eos_id)],
    )
    return tokenizer


def tokenize_split(
    tokenizer: Tokenizer,
    records: list[dict[str, object]],
    output_path: Path,
) -> int:
    token_count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as destination:
        for record in records:
            text = str(record["text"])
            encoded = tokenizer.encode(text)
            if not encoded.ids or encoded.ids[0] != tokenizer.token_to_id("[BOS]"):
                raise RuntimeError("Encoded story is missing its BOS token.")
            if encoded.ids[-1] != tokenizer.token_to_id("[EOS]"):
                raise RuntimeError("Encoded story is missing its EOS token.")

            token_count += len(encoded.ids)
            output = {
                "id": record["id"],
                "text": text,
                "tokens": encoded.tokens,
                "input_ids": encoded.ids,
            }
            destination.write(json.dumps(output, ensure_ascii=False) + "\n")
    return token_count


def rebuild(source_path: Path, seed: int) -> None:
    if not source_path.is_file():
        raise FileNotFoundError(f"TinyStories input file does not exist: {source_path}")

    stories = read_stories(source_path)
    splits = split_stories(stories, seed)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    TOKENIZED_DIR.mkdir(parents=True, exist_ok=True)
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)

    for split, records in splits.items():
        write_jsonl(DATASET_DIR / f"{split}.jsonl", records)

    tokenizer = train_tokenizer(splits["train"])
    tokenizer_path = TOKENIZER_DIR / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    tokenizer.model.save(str(TOKENIZER_DIR))

    token_counts = {}
    for split, records in splits.items():
        token_counts[split] = tokenize_split(
            tokenizer,
            records,
            TOKENIZED_DIR / f"{split}.jsonl",
        )

    sample_text = splits["train"][0]["text"]
    sample_encoding = tokenizer.encode(str(sample_text))
    decoded_sample = tokenizer.decode(sample_encoding.ids)
    if decoded_sample != sample_text:
        raise RuntimeError("Tokenizer sample failed to round-trip through decode.")

    metadata = {
        "dataset": "TinyStories",
        "source_file": source_path.name,
        "source_file_role": "The supplied file is named as a TinyStories validation split.",
        "derived_splits_note": (
            "Train, validation, and test partitions were generated from the "
            "supplied validation file because no train/test files were provided. "
            "These are not official TinyStories splits or independent benchmark data."
        ),
        "source_story_count": len(stories),
        "split_seed": seed,
        "split_ratios": {
            "train": TRAIN_RATIO,
            "validation": VALIDATION_RATIO,
            "test": TEST_RATIO,
        },
        "records": {split: len(records) for split, records in splits.items()},
        "token_counts_including_boundaries": token_counts,
        "tokenizer": str(tokenizer_path.relative_to(BASE_DIR)),
        "algorithm": "byte-level BPE",
        "requested_vocab_size": VOCAB_SIZE,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "minimum_token_frequency": MIN_FREQUENCY,
        "special_tokens": {
            token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS
        },
        "sequence_boundaries": ["[BOS]", "[EOS]"],
        "padding": "Not applied; pad dynamically when forming batches.",
        "tokenizer_trained_on": "train split only",
    }
    (DATASET_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("TinyStories tokenizer pipeline completed.")
    print(f"Stories read: {len(stories)}")
    for split, records in splits.items():
        print(
            f"{split}: {len(records)} stories, {token_counts[split]} tokens "
            f"(including BOS/EOS)"
        )
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Dataset output: {DATASET_DIR}")
    print(f"Tokenizer output: {TOKENIZER_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split a TinyStories text file, train a Byte-Level BPE tokenizer "
            "on train only, and tokenize all splits."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the TinyStories .txt file; stories use <|endoftext|> separators.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rebuild(arguments.input.expanduser().resolve(), arguments.seed)


if __name__ == "__main__":
    main()
