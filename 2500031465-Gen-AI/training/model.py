import torch
from torch import nn

from samplellm.feed_forward import FeedForward
from samplellm.gpt_embedding import GPTEmbedding


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(embed_dim)
        self.feed_forward = FeedForward(embed_dim, dropout=0.1)
        self.feed_forward_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_length = x.shape[1]
        causal_mask = torch.triu(
            torch.ones(seq_length, seq_length, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        attention_output, _ = self.attention(
            x,
            x,
            x,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = self.attention_norm(x + attention_output)
        return self.feed_forward_norm(x + self.feed_forward(x))


class CharacterLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        embed_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.embedding = GPTEmbedding(
            vocab_size=vocab_size,
            block_size=block_size,
            embed_dim=embed_dim,
        )
        self.blocks = nn.Sequential(
            *(TransformerBlock(embed_dim, num_heads) for _ in range(num_layers))
        )
        self.output = nn.Linear(embed_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.embedding(input_ids)))
