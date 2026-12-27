"""Compact decoder-only Transformer language model implemented with PyTorch."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from cluster_ai.generation_limits import validate_generation_request


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        if type(n_embd) is not int or n_embd < 1:
            raise ValueError("n_embd must be a positive integer.")
        if type(n_head) is not int or n_head < 1:
            raise ValueError("n_head must be a positive integer.")
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head.")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(float(dropout)) or not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be a finite number between 0 and 1.")
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=-1)
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=~mask,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        return self.resid_dropout(self.proj(attended))


class FeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ffwd(self.ln2(x))


class ClusterLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 64,
        n_embd: int = 128,
        n_head: int = 4,
        n_layer: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (vocab_size, block_size, n_embd, n_head, n_layer)):
            raise ValueError("vocab_size, block_size, n_embd, n_head, and n_layer must be positive integers.")
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head.")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(float(dropout)) or not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be a finite number between 0 and 1.")
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[TransformerBlock(n_embd, n_head, dropout) for _ in range(n_layer)]
        )
        self.final_norm = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not isinstance(idx, torch.Tensor) or idx.ndim != 2:
            raise ValueError("idx must be a two-dimensional token tensor.")
        if idx.dtype != torch.long:
            raise ValueError("idx must use torch.long token IDs.")
        if idx.size(0) < 1 or idx.size(1) < 1:
            raise ValueError("idx must contain at least one sequence and one token.")
        if torch.any(idx < 0) or torch.any(idx >= self.token_embedding.num_embeddings):
            raise ValueError("idx contains token IDs outside the model vocabulary.")
        _, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size {self.block_size}.")
        if targets is not None:
            if not isinstance(targets, torch.Tensor) or targets.shape != idx.shape:
                raise ValueError("targets must be a tensor with the same shape as idx.")
            if targets.dtype != torch.long:
                raise ValueError("targets must use torch.long token IDs.")
            valid_targets = targets != -100
            if torch.any(targets[valid_targets] < 0) or torch.any(
                targets[valid_targets] >= self.token_embedding.num_embeddings
            ):
                raise ValueError("targets contain token IDs outside the model vocabulary.")
        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        loss = None
        if targets is not None:
            flattened_targets = targets.reshape(-1)
            if torch.all(flattened_targets == -100):
                # A fully masked batch has no supervised signal. Return a
                # differentiable zero instead of NaN from mean cross-entropy.
                loss = logits.sum() * 0.0
            else:
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), flattened_targets)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 40,
        repetition_penalty: float = 1.08,
        stop_sequences: list[list[int]] | None = None,
        do_sample: bool = True,
    ) -> torch.Tensor:
        """Generate tokens and stop when any configured token sequence appears."""
        if not isinstance(idx, torch.Tensor) or idx.ndim != 2 or idx.size(0) < 1 or idx.size(1) < 1:
            raise ValueError("idx must be a non-empty two-dimensional token tensor.")
        if idx.dtype != torch.long:
            raise ValueError("idx must use torch.long token IDs.")
        if torch.any(idx < 0) or torch.any(idx >= self.token_embedding.num_embeddings):
            raise ValueError("idx contains token IDs outside the model vocabulary.")
        if isinstance(max_new_tokens, bool) or type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer.")
        validate_generation_request(idx.size(1), max_new_tokens, idx.size(0))
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("temperature must be a finite number greater than zero.")
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer or None.")
        if isinstance(repetition_penalty, bool) or not isinstance(repetition_penalty, (int, float)) or not math.isfinite(float(repetition_penalty)) or repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be finite and at least 1.0.")
        if type(do_sample) is not bool:
            raise ValueError("do_sample must be a boolean.")
        if stop_sequences is not None:
            if not isinstance(stop_sequences, list):
                raise ValueError("stop_sequences must be a list of token-ID lists.")
            for sequence in stop_sequences:
                if not isinstance(sequence, list) or not sequence:
                    raise ValueError("stop sequences must be non-empty token-ID lists.")
                if any(type(token) is not int or token < 0 or token >= self.token_embedding.num_embeddings for token in sequence):
                    raise ValueError("stop sequences contain invalid token IDs.")

        self.eval()
        for _ in range(max_new_tokens):
            context = idx[:, -self.block_size:]
            logits, _ = self(context)
            next_logits = logits[:, -1, :].clone()

            if repetition_penalty > 1.0:
                recent = idx[:, -min(idx.size(1), 64):]
                for batch_index in range(recent.size(0)):
                    seen = torch.unique(recent[batch_index])
                    values = next_logits[batch_index, seen]
                    next_logits[batch_index, seen] = torch.where(
                        values > 0, values / repetition_penalty, values * repetition_penalty
                    )

            next_logits = next_logits / temperature
            if top_k is not None and top_k < next_logits.size(-1):
                threshold = torch.topk(next_logits, top_k, dim=-1).values[:, -1, None]
                next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

            if do_sample:
                probabilities = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
            else:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            idx = torch.cat((idx, next_token), dim=1)

            if stop_sequences:
                for sequence in stop_sequences:
                    stop = torch.tensor(sequence, dtype=idx.dtype, device=idx.device)
                    if idx.size(1) >= stop.numel() and torch.any(
                        torch.all(idx[:, -stop.numel():] == stop.unsqueeze(0), dim=1)
                    ):
                        return idx
        return idx

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 40,
        repetition_penalty: float = 1.08,
        stop_sequences: list[list[int]] | None = None,
        do_sample: bool = True,
    ) -> list[torch.Tensor]:
        """Generate each prompt independently and return variable-length rows.

        ``generate`` uses a dense tensor and therefore stops the whole batch when
        any row matches a stop sequence. This method keeps each row independent,
        which is useful when stop conditions produce different output lengths.
        """
        if not isinstance(prompts, torch.Tensor) or prompts.ndim != 2 or prompts.size(0) < 1:
            raise ValueError("prompts must be a non-empty two-dimensional token tensor.")
        validate_generation_request(prompts.size(1), max_new_tokens, prompts.size(0))
        return [
            self.generate(
                prompts[index:index + 1], max_new_tokens, temperature, top_k,
                repetition_penalty, stop_sequences, do_sample,
            )[0]
            for index in range(prompts.size(0))
        ]

    def stream_generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 40,
        repetition_penalty: float = 1.08,
        stop_sequences: list[list[int]] | None = None,
        is_cancelled=None,
        do_sample: bool = True,
    ):
        """Yield one generated token at a time and stop promptly on cancellation."""
        if is_cancelled is not None and not callable(is_cancelled):
            raise ValueError("is_cancelled must be callable or None.")
        current = prompt
        for _ in range(max_new_tokens):
            if is_cancelled is not None and is_cancelled():
                return
            updated = self.generate(
                current, 1, temperature, top_k, repetition_penalty, stop_sequences,
                do_sample,
            )
            token = updated[:, -1:]
            current = torch.cat((current, token), dim=1)
            yield token
            if stop_sequences and any(
                current.size(1) >= len(stop)
                and torch.equal(current[0, -len(stop):], torch.tensor(stop, device=current.device))
                for stop in stop_sequences
            ):
                return
