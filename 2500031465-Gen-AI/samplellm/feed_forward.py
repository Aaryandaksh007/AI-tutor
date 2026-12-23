import torch
from torch import Tensor, nn


class FeedForward(nn.Module):
    """Transformer feed-forward block that preserves the embedding dimension."""

    def __init__(self, embed_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


if __name__ == "__main__":
    embed_dim = 128
    batch_size = 1
    seq_length = 5

    x = torch.randn(batch_size, seq_length, embed_dim)
    model = FeedForward(embed_dim)
    output = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", output.shape)
    print("Feed Forward Network test completed!")
