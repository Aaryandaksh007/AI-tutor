from pathlib import Path
from typing import Dict, Optional, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class GPTService:
    def __init__(
        self,
        model_name_or_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        model_source = str(model_name_or_path)
        local_path = Path(model_name_or_path).expanduser()
        if local_path.exists():
            model_source = str(local_path.resolve())

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_source)
        self.model = AutoModelForCausalLM.from_pretrained(model_source).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
    ) -> str:
        if not prompt.strip():
            raise ValueError("prompt cannot be empty")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        generation_options: Dict[str, Union[bool, float]] = {
            "do_sample": temperature > 0
        }
        if temperature > 0:
            generation_options["temperature"] = temperature

        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            **generation_options,
        )
        return self.tokenizer.decode(output[0], skip_special_tokens=True)
