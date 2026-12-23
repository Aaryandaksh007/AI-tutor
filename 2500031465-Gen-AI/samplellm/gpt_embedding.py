import torch
from torch import Tensor, nn


VOCAB_SIZE = 8000
BLOCK_SIZE = 512
EMBED_DIM = 128


class GPTEmbedding(nn.Module):
    """Combine learned token and positional embeddings for GPT inputs."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        block_size: int = BLOCK_SIZE,
        embed_dim: int = EMBED_DIM,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)

    def forward(self, input_ids: Tensor) -> Tensor:
        _, seq_length = input_ids.shape
        if seq_length > self.block_size:
            raise ValueError(
                f"Sequence length {seq_length} exceeds block size {self.block_size}."
            )

        positions = torch.arange(seq_length, device=input_ids.device)
        return self.token_embedding(input_ids) + self.position_embedding(positions)


if __name__ == "__main__":
    model = GPTEmbedding()
    input_ids = torch.tensor([[2, 278, 292, 111, 249]])
    output = model(input_ids)
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Input shape:", tuple(input_ids.shape))
    print("Output shape:", tuple(output.shape))
    print("Expected shape:", (1, 5, EMBED_DIM))
    print("Trainable parameters:", parameter_count)
    print("Embedding test completed!")
