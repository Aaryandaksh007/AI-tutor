import json
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
except ImportError:
    print("ERROR: The 'tokenizers' package is not installed.")
    print("Install it in your model_training virtual environment:")
    print("python -m pip install tokenizers")
    raise SystemExit(1)


BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "text_corpus"
    / "train.jsonl"
)
OUTPUT_DIR = BASE_DIR / "tokenizer" / "dsa_bpe_v1"
TEMP_TEXT_FILE = OUTPUT_DIR / "training_text.txt"

# A modest starting vocabulary for this small educational corpus.
VOCAB_SIZE = 1000
MIN_FREQUENCY = 2

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
]


def extract_training_text(jsonl_path, text_path):
    record_count = 0

    with jsonl_path.open("r", encoding="utf-8") as source, \
         text_path.open("w", encoding="utf-8") as destination:

        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            text = item.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue

            # One record per paragraph, with a separator between records.
            destination.write(text.strip())
            destination.write("\n\n")
            record_count += 1

    return record_count


def main():
    # ByteLevel BPE tokens can contain characters such as ``Ġ`` that are not
    # representable by the default Windows cp1252 console encoding.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not TRAIN_FILE.exists():
        print("ERROR: Training text file not found:")
        print(TRAIN_FILE)
        print("Run prepare_text_corpus.py first.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 1: Extracting text from training JSONL...")
    record_count = extract_training_text(TRAIN_FILE, TEMP_TEXT_FILE)
    print(f"Training records used: {record_count}")

    if record_count == 0:
        print("ERROR: No training text was found.")
        return

    print("\nStep 2: Creating a Byte-Pair Encoding (BPE) tokenizer...")
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    # IMPORTANT: Train only on the training split.
    # Validation and test data are deliberately not used here.
    tokenizer.train([str(TEMP_TEXT_FILE)], trainer)

    print("\nStep 3: Saving tokenizer files...")
    tokenizer.save(str(OUTPUT_DIR / "tokenizer.json"))
    tokenizer.model.save(str(OUTPUT_DIR))

    actual_vocab_size = tokenizer.get_vocab_size()
    vocab = tokenizer.get_vocab()

    print("\nStep 4: Testing the tokenizer...")
    sample = (
        "A stack follows the LIFO principle. "
        "Binary search has O(log n) time complexity."
    )
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded.ids)

    print(f"Sample text : {sample}")
    print(f"Token IDs   : {encoded.ids}")
    print(f"Tokens      : {encoded.tokens}")
    print(f"Token count : {len(encoded.ids)}")
    print(f"Decoded text: {decoded}")

    print("\nSpecial token IDs:")
    for token in SPECIAL_TOKENS:
        token_id = vocab.get(token)
        print(f"  {token}: {token_id}")

    report = [
        "AI Tutor DSA - BPE Tokenizer Training Report",
        "============================================",
        f"Training input: {TRAIN_FILE}",
        f"Training records used: {record_count}",
        f"Requested vocabulary size: {VOCAB_SIZE}",
        f"Actual vocabulary size: {actual_vocab_size}",
        f"Minimum token frequency: {MIN_FREQUENCY}",
        "Training split only: Yes",
        "Validation/test data used for tokenizer training: No",
        "",
        "Special tokens:",
    ]

    for token in SPECIAL_TOKENS:
        report.append(f"  {token}: {vocab.get(token)}")

    report.extend([
        "",
        f"Sample token count: {len(encoded.ids)}",
        f"Sample decoded text: {decoded}",
        "",
        f"Saved tokenizer folder: {OUTPUT_DIR}",
    ])

    (OUTPUT_DIR / "bpe_training_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nBPE TOKENIZER TRAINING COMPLETED")
    print("--------------------------------")
    print(f"Actual vocabulary size: {actual_vocab_size}")
    print(f"Saved files in:\n{OUTPUT_DIR}")
    print("\nPlease share bpe_training_report.txt and the terminal output.")


if __name__ == "__main__":
    main()
