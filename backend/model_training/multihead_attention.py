import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.output = nn.Linear(embed_dim, embed_dim)

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_length, _ = x.shape

        # Generate Q, K, and V, then split them into attention heads.
        qkv = self.qkv(x)
        qkv = qkv.reshape(
            batch_size,
            seq_length,
            3,
            self.num_heads,
            self.head_dim,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        causal_mask = torch.tril(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool,
            )
        )
        scores = scores.masked_fill(~causal_mask, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)
        context = torch.matmul(attention_weights, value)

        context = context.transpose(1, 2).contiguous()
        context = context.reshape(batch_size, seq_length, self.embed_dim)

        output = self.output(context)
        return self.output_dropout(output)


if __name__ == "__main__":
    embed_dim = 128
    num_heads = 4
    batch_size = 1
    seq_length = 5

    x = torch.randn(batch_size, seq_length, embed_dim)
    model = CausalMultiHeadSelfAttention(embed_dim, num_heads)
    output = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", output.shape)
    print("Head dimension:", model.head_dim)
    print("Causal multi-head attention test completed!")
