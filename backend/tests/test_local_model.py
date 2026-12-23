import asyncio
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from routers.local_model import (
    generate_text,
    local_model_status,
)
from schemas import (
    LocalGenerationRequest,
    LocalGenerationResponse,
    LocalModelStatus,
)
from services.local_model_service import (
    LocalModelUnavailable,
    UnsupportedPromptCharacters,
    generate_local_text,
)


class LocalModelRouteTests(unittest.TestCase):
    def test_status_reports_optional_runtime_state(self) -> None:
        expected = LocalModelStatus(available=False, message="PyTorch is not installed.")
        with patch("routers.local_model.get_local_model_status", return_value=expected):
            self.assertEqual(asyncio.run(local_model_status()), expected)

    def test_generation_returns_model_output(self) -> None:
        expected = LocalGenerationResponse(
            generated_text="Once upon a time, a child",
            tokens_generated=8,
            device="cpu",
        )
        request = LocalGenerationRequest(prompt="Once upon a time, ", max_new_tokens=8)
        with patch("routers.local_model.generate_local_text", return_value=expected):
            self.assertEqual(asyncio.run(generate_text(request)), expected)

    def test_generation_exposes_unavailable_runtime(self) -> None:
        request = LocalGenerationRequest(prompt="Once upon a time, ")
        with patch(
            "routers.local_model.generate_local_text",
            side_effect=LocalModelUnavailable("PyTorch is not installed."),
        ):
            with self.assertRaises(HTTPException) as caught:
                asyncio.run(generate_text(request))
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.detail, "PyTorch is not installed.")

    def test_generation_rejects_unknown_vocabulary(self) -> None:
        request = LocalGenerationRequest(prompt="some unsupported prompt")
        with patch(
            "routers.local_model.generate_local_text",
            side_effect=UnsupportedPromptCharacters("Unknown characters."),
        ):
            with self.assertRaises(HTTPException) as caught:
                asyncio.run(generate_text(request))
        self.assertEqual(caught.exception.status_code, 422)
        self.assertEqual(caught.exception.detail, "Unknown characters.")

    def test_unreadable_checkpoint_is_reported_as_unavailable(self) -> None:
        request = LocalGenerationRequest(prompt="Once upon a time, ")
        with (
            patch(
                "services.local_model_service.get_local_model_status",
                return_value=LocalModelStatus(available=True, message="ready"),
            ),
            patch(
                "services.local_model_service._load_model",
                side_effect=RuntimeError("incompatible weights"),
            ),
        ):
            with self.assertRaises(LocalModelUnavailable):
                generate_local_text(request)


if __name__ == "__main__":
    unittest.main()
