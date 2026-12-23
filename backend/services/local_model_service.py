import importlib.util
import os
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

from schemas import LocalGenerationRequest, LocalGenerationResponse, LocalModelStatus


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent.parent
    / "model_training"
    / "checkpoints"
    / "tinystories_transformer.pt"
)


class LocalModelUnavailable(RuntimeError):
    """Raised when the optional TinyStories model cannot run."""


class UnsupportedPromptCharacters(ValueError):
    """Raised when a prompt contains characters absent from the model vocabulary."""


def _checkpoint_path() -> Path:
    configured_path = os.getenv("LOCAL_MODEL_CHECKPOINT")
    return Path(configured_path).expanduser() if configured_path else DEFAULT_CHECKPOINT


def get_local_model_status() -> LocalModelStatus:
    if importlib.util.find_spec("torch") is None:
        return LocalModelStatus(
            available=False,
            message=(
                "PyTorch is not installed. Activate the backend environment and "
                "install backend/requirements-local-model.txt to enable this demo."
            ),
        )
    if not _checkpoint_path().is_file():
        return LocalModelStatus(
            available=False,
            message=f"TinyStories checkpoint not found: {_checkpoint_path()}",
        )
    return LocalModelStatus(
        available=True,
        message="TinyStories character model is ready (experimental, CPU or CUDA).",
    )


@lru_cache(maxsize=1)
def _load_model(checkpoint_path: str) -> tuple[Any, dict[str, int], dict[int, str], int, Any]:
    import torch

    from model_training.tinystories_model import CharacterLanguageModel

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    char_to_id = checkpoint["char_to_id"]
    id_to_char = {
        int(index): character
        for index, character in checkpoint["id_to_char"].items()
    }
    model = CharacterLanguageModel(
        vocab_size=len(char_to_id),
        block_size=int(checkpoint["block_size"]),
        embed_dim=int(checkpoint["embed_dim"]),
        num_heads=int(checkpoint["num_heads"]),
        num_layers=int(checkpoint["num_layers"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, char_to_id, id_to_char, int(checkpoint["block_size"]), torch


def generate_local_text(request: LocalGenerationRequest) -> LocalGenerationResponse:
    status = get_local_model_status()
    if not status.available:
        raise LocalModelUnavailable(status.message)

    checkpoint_path = str(_checkpoint_path().resolve())
    try:
        model, char_to_id, id_to_char, block_size, torch = _load_model(checkpoint_path)
    except (
        EOFError,
        KeyError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise LocalModelUnavailable(
            "The TinyStories checkpoint could not be loaded. Check that it is a "
            "compatible character-model checkpoint."
        ) from error
    unknown_characters = sorted(set(request.prompt) - set(char_to_id))
    if unknown_characters:
        displayed = ", ".join(repr(character) for character in unknown_characters[:8])
        raise UnsupportedPromptCharacters(
            f"The local model vocabulary does not contain: {displayed}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    input_ids = torch.tensor(
        [[char_to_id[character] for character in request.prompt[-block_size:]]],
        dtype=torch.long,
        device=device,
    )
    generated = request.prompt

    with torch.inference_mode():
        for _ in range(request.max_new_tokens):
            logits = model(input_ids)[:, -1, :]
            if request.temperature == 0:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                probabilities = torch.softmax(logits / request.temperature, dim=-1)
                next_id = int(torch.multinomial(probabilities, num_samples=1).item())
            generated += id_to_char[next_id]
            next_token = torch.tensor([[next_id]], dtype=torch.long, device=device)
            input_ids = torch.cat((input_ids, next_token), dim=1)[:, -block_size:]

    return LocalGenerationResponse(
        generated_text=generated,
        tokens_generated=request.max_new_tokens,
        device=str(device),
    )
