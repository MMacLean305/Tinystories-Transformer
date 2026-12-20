"""Decoder-only language model with explicit causal self-attention."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    d_model: int
    n_heads: int
    n_layers: int
    context_length: int
    vocab_size: int


class MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, 4 * config.d_model)
        self.fc2 = nn.Linear(4 * config.d_model, config.d_model)
        self.gelu = nn.GELU(approximate="tanh")

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        return x


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.d_model % config.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_attention = config.d_model // config.n_heads

        self.W_k = nn.Linear(config.d_model, self.d_attention * config.n_heads)
        self.W_q = nn.Linear(config.d_model, self.d_attention * config.n_heads)
        self.W_v = nn.Linear(config.d_model, self.d_attention * config.n_heads)
        self.W_o = nn.Linear(self.d_attention * config.n_heads, config.d_model)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.context_length, config.context_length)).view(
                1, 1, config.context_length, config.context_length
            ),
            persistent=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        B, S, D = x.shape
        H = D // self.d_attention
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        # Split into [batch, heads, sequence, head width].
        Q = Q.reshape(B, S, H, self.d_attention).transpose(1, 2)
        K = K.reshape(B, S, H, self.d_attention).transpose(1, 2)
        V = V.reshape(B, S, H, self.d_attention).transpose(1, 2)
        A = (Q @ K.transpose(-2, -1)) / (self.d_attention ** 0.5)
        # Mask future keys before softmax so they get zero probability.
        mask = self.causal_mask[:, :, :S, :S]
        A = A.masked_fill(mask == 0, float("-inf"))
        A = torch.softmax(A, dim=-1)
        out = A @ V
        out = out.transpose(1, 2).reshape(B, S, D)
        out = self.W_o(out)

        return out


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.mlp = MLP(config)
        self.attention = CausalAttention(config)
        self.pre_layer_norm = nn.LayerNorm(config.d_model)
        self.post_layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, x: Tensor) -> Tensor:
        out = self.pre_layer_norm(x)
        out = self.attention(out)
        x = x + out
        out = self.post_layer_norm(x)
        out = self.mlp(out)
        out = x + out
        return out


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embeddings = nn.Embedding(config.context_length, config.d_model)
        self.backbone = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.n_layers)]
        )
        self.final_layer_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.zeros_(module.bias)
                torch.nn.init.ones_(module.weight)

    def forward(self, x: Tensor) -> Tensor:
        """Map token IDs [batch, time] to logits [batch, time, vocabulary]."""
        length = x.size(1)
        if not 1 <= length <= self.config.context_length:
            raise ValueError(f"Expected 1 to {self.config.context_length} tokens")
        positions = torch.arange(length, device=x.device)
        out = self.embeddings(x) + self.position_embeddings(positions)
        for block in self.backbone:
            out = block(out)
        return self.lm_head(self.final_layer_norm(out))

    @torch.no_grad()
    def generate(self, x: Tensor, num_new_tokens: int) -> Tensor:
        """Append greedy predictions, cropping only the model input."""
        for _ in range(num_new_tokens):
            window = x[:, -self.config.context_length:]
            logits = self(window)[:, -1, :]
            highest = torch.argmax(logits, dim=-1, keepdim=True)
            x = torch.cat((x, highest), dim=1)
        return x

    def get_loss_on_batch(self, input_ids: Tensor) -> Tensor:
        """Predict each token from its prefix."""
        if input_ids.size(1) < 2:
            raise ValueError("Need at least two tokens for next-token loss")
        inputs = input_ids[:, :-1]
        targets = input_ids[:, 1:]
        logits = self(inputs)
        return F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
        )
