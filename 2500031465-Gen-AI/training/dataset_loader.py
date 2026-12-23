import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class TinyStoriesCharDataset(Dataset):
    """Character-level next-token dataset for TinyStories JSONL files."""

    def __init__(
        self,
        dataset_path: str | Path,
        block_size: int = 128,
    ) -> None:
        self.block_size = block_size
        source_path = Path(dataset_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Dataset not found: {source_path}")

        stories: list[str] = []
        with source_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                story = json.loads(line)
                if "text" not in story:
                    raise ValueError(
                        f"Story on line {line_number} is missing the 'text' field"
                    )
                stories.append(str(story["text"]))

        if not stories:
            raise ValueError(f"Dataset contains no stories: {source_path}")

        self.text = "\n".join(stories)
        self.characters = sorted(set(self.text))
        self.char_to_id = {
            character: index for index, character in enumerate(self.characters)
        }
        self.id_to_char = {
            index: character for character, index in self.char_to_id.items()
        }
        self.encoded = torch.tensor(
            [self.char_to_id[character] for character in self.text],
            dtype=torch.long,
        )

        if len(self.encoded) < block_size + 1:
            raise ValueError(
                f"Dataset is too short for block_size={block_size}: "
                f"need at least {block_size + 1} characters"
            )

    @property
    def vocab_size(self) -> int:
        return len(self.characters)

    def __len__(self) -> int:
        return len(self.encoded) - self.block_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self.encoded[index : index + self.block_size]
        targets = self.encoded[index + 1 : index + self.block_size + 1]
        return inputs, targets

