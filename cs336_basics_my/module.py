import math
import os
import typing
from collections.abc import Callable, Iterable
from typing import overload, override

import einops
import jaxtyping as jt
import torch
from beartype import beartype as typechecker
from torch import Tensor, nn
from torch.optim.optimizer import ParamsT


class Linear(nn.Module):
    def __init__(
        self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()
        self.weight: jt.Float[torch.nn.Parameter, "out in"] = torch.nn.Parameter(
            data=torch.empty((out_features, in_features), dtype=dtype, device=device)
        )
        std: float = math.sqrt(2.0 / (in_features + out_features))
        _ = nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)

    @override
    #@jt.jaxtyped(typechecker=typechecker)
    def forward(self, x: jt.Float[torch.Tensor, "... in"]) -> jt.Float[torch.Tensor, "... out"]:
        return x @ self.weight.T

    if typing.TYPE_CHECKING:

        @override
        def __call__(self, x: jt.Float[torch.Tensor, "... in"]) -> jt.Float[torch.Tensor, "... out"]: ...


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.weight: jt.Float[torch.nn.Parameter, "num_embeddings embedding_dim"] = torch.nn.Parameter(
            data=torch.empty((num_embeddings, embedding_dim), dtype=dtype, device=device)
        )
        std: float = 1
        _ = nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)

    @override
    #@jt.jaxtyped(typechecker=typechecker)
    def forward(self, token_ids: jt.Integer[torch.Tensor, "..."]) -> jt.Float[torch.Tensor, "... embedding_dim"]:
        return self.weight[token_ids]

    if typing.TYPE_CHECKING:

        @override
        def __call__(self, x: jt.Integer[torch.Tensor, "..."]) -> jt.Float[torch.Tensor, "... embedding_dim"]: ...


class RMSNorm(nn.Module):
    def __init__(
        self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()
        self.weight: jt.Float[torch.nn.Parameter, d_model] = torch.nn.Parameter(
            data=torch.ones((d_model,), dtype=dtype, device=device)
        )
        self.eps = eps
        self.d_model = d_model

    @override
    #@jt.jaxtyped(typechecker=typechecker)
    def forward(self, x: jt.Float[torch.Tensor, "... d_model"]) -> jt.Float[torch.Tensor, "... d_model"]:
        dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.sum(x**2, dim=-1, keepdim=True) / self.d_model + self.eps)
        return (self.weight * x / rms).to(dtype)

    if typing.TYPE_CHECKING:

        @override
        def __call__(self, x: jt.Float[torch.Tensor, "... d_model"]) -> jt.Float[torch.Tensor, "... d_model"]: ...


def silu(x: jt.Float[torch.Tensor, "..."]) -> jt.Float[torch.Tensor, "..."]:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.w1: jt.Float[torch.Tensor, " d_ff d_model"] = torch.nn.Parameter(
            data=torch.empty(
                (
                    d_ff,
                    d_model,
                ),
                dtype=dtype,
                device=device,
            )
        )
        self.w2: jt.Float[torch.Tensor, " d_model d_ff"] = torch.nn.Parameter(
            data=torch.empty(
                (
                    d_model,
                    d_ff,
                ),
                dtype=dtype,
                device=device,
            )
        )
        self.w3: jt.Float[torch.Tensor, " d_ff d_model"] = torch.nn.Parameter(
            data=torch.empty(
                (
                    d_ff,
                    d_model,
                ),
                dtype=dtype,
                device=device,
            )
        )
        std: float = math.sqrt(2.0 / (d_model + d_ff))
        _ = nn.init.trunc_normal_(self.w1, std=std, a=-3 * std, b=3 * std)
        _ = nn.init.trunc_normal_(self.w2, std=std, a=-3 * std, b=3 * std)
        _ = nn.init.trunc_normal_(self.w3, std=std, a=-3 * std, b=3 * std)

    @override
    #@jt.jaxtyped(typechecker=typechecker)
    def forward(self, x: jt.Float[torch.Tensor, "... d_model"]) -> jt.Float[torch.Tensor, "... d_model"]:
        w1x = einops.einsum(self.w1, x, "d_ff d_model, ... d_model -> ... d_ff")
        w3x = einops.einsum(self.w3, x, "d_ff d_model, ... d_model -> ... d_ff")
        sw1xw3x = silu(w1x) * w3x
        return einops.einsum(self.w2, sw1xw3x, "d_model d_ff, ... d_ff -> ... d_model")

    if typing.TYPE_CHECKING:

        @override
        def __call__(self, x: jt.Float[torch.Tensor, "... d_model"]) -> jt.Float[torch.Tensor, "... d_model"]: ...


def rotate_even_odd(x: jt.Float[torch.Tensor, "... d_k"]) -> jt.Float[torch.Tensor, "... d_k"]:
    answ = torch.empty_like(x)
    answ[..., ::2] = -x[..., 1::2]
    answ[..., 1::2] = x[..., ::2]
    return answ


class RoPE(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        denom = torch.pow(theta, -((torch.arange(d_k, device=device) // 2).to(torch.float32) * (2 / d_k))).view(1, -1)
        nom = torch.arange(max_seq_len, device=device).to(torch.float32).view(-1, 1)
        thetas: jt.Float[torch.Tensor, "max_seq_len d_k"] = nom * denom
        self.sin: jt.Float[torch.Tensor, "max_seq_len d_k"]
        self.cos: jt.Float[torch.Tensor, "max_seq_len d_k"]
        self.register_buffer("sin", torch.sin(thetas), persistent=False)
        self.register_buffer("cos", torch.cos(thetas), persistent=False)

    @override
    #@jt.jaxtyped(typechecker=typechecker)
    def forward(
        self, x: jt.Float[torch.Tensor, "... seq_len d_k"], token_positions: jt.Integer[torch.Tensor, "... seq_len"]
    ) -> jt.Float[torch.Tensor, "... seq_len d_k"]:
        sin = self.sin[token_positions, :]
        cos = self.cos[token_positions, :]
        return x * cos + rotate_even_odd(x) * sin

    if typing.TYPE_CHECKING:

        @override
        def __call__(
            self,
            x: jt.Float[torch.Tensor, "... seq_len d_k"],
            token_positions: jt.Integer[torch.Tensor, "... seq_len d_k"],
        ) -> jt.Float[torch.Tensor, "... seq_len d_k"]: ...


def softmax(x: jt.Float[torch.Tensor, "..."], dim=-1) -> jt.Float[torch.Tensor, "..."]:
    x_max: jt.Float[torch.Tensor, ...] = x - x.max(dim=dim, keepdim=True)[0]
    exp = torch.exp(x_max)
    return exp / exp.sum(dim=dim, keepdim=True)


#@jt.jaxtyped(typechecker=typechecker)
def scaled_dot_product_attention(
    q: jt.Float[torch.Tensor, "... query_len d_k"],
    k: jt.Float[torch.Tensor, "... seq_len d_k"],
    v: jt.Float[torch.Tensor, "... seq_len d_v"],
    mask: jt.Bool[torch.Tensor, "... query_len seq_len"] | None = None,
) -> jt.Float[torch.Tensor, "... query_len d_v"]:
    inverse_sqrt_dk = 1.0 / math.sqrt(k.shape[-1])
    qkt = einops.einsum(q, k, "... query_len d_k, ... seq_len d_k -> ... query_len seq_len")
    if mask is not None:
        qkt = torch.where(mask, qkt, float("-inf"))
    return einops.einsum(
        softmax(qkt * inverse_sqrt_dk, dim=-1), v, "... query_len seq_len, ... seq_len d_v -> ... query_len d_v"
    )


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        rope: RoPE | None = None,
    ) -> None:
        super().__init__()
        self.weight: jt.Float[torch.nn.Parameter, "3*d_model d_model"] = torch.nn.Parameter(
            data=torch.empty((3 * d_model, d_model), dtype=dtype, device=device)
        )
        self.WO: jt.Float[torch.nn.Parameter, "d_model d_model"] = torch.nn.Parameter(
            data=torch.empty((d_model, d_model), dtype=dtype, device=device)
        )
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_h = d_model // num_heads
        std: float = math.sqrt(1.0 / (d_model))
        _ = nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)
        _ = nn.init.trunc_normal_(self.WO, std=std, a=-3 * std, b=3 * std)
        self.rope = rope

    @override
    #@jt.jaxtyped(typechecker=typechecker)
    def forward(
        self,
        x: jt.Float[torch.Tensor, "... seq_len d_model"],
        token_positions: jt.Int[Tensor, " ... seq_len"] | None = None,
    ) -> jt.Float[torch.Tensor, "... seq_len d_model"]:
        QKV: jt.Float[torch.Tensor, "... seq_len d_model_times_3"] = x @ self.weight.T

        Q = einops.rearrange(
            QKV[..., : self.d_model], "... seq_len (h d_h) -> ... h seq_len d_h", h=self.num_heads, d_h=self.d_h
        )
        K = einops.rearrange(
            QKV[..., self.d_model : 2 * self.d_model],
            "... seq_len (h d_h) -> ... h seq_len d_h",
            h=self.num_heads,
            d_h=self.d_h,
        )
        V = einops.rearrange(
            QKV[..., 2 * self.d_model :], "... seq_len (h d_h) -> ... h seq_len d_h", h=self.num_heads, d_h=self.d_h
        )
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(x.shape[-2], device=x.device)
            Q = self.rope(Q, token_positions)  # pyright: ignore[reportConstantRedefinition]
            K = self.rope(K, token_positions)  # pyright: ignore[reportConstantRedefinition]
        # TODO: in theory, mask could be provided to forward for more flexibility. But not now
        # especially since interface actually requires token_positions (see tests)
        mask: jt.Float[torch.Tensor, "queires keys"] = torch.tril(
            torch.ones((x.shape[-2], x.shape[-2]), device=x.device, dtype=torch.bool)
        )
        sdpa = einops.rearrange(
            scaled_dot_product_attention(Q, K, V, mask), "... h query_len d_v -> ... query_len (h d_v)"
        )
        return sdpa @ self.WO.T

    if typing.TYPE_CHECKING:

        @override
        def __call__(
            self,
            x: jt.Float[torch.Tensor, "... seq_len d_model"],
            token_positions: jt.Int[Tensor, " ... seq_len"] | None = None,
        ) -> jt.Float[torch.Tensor, "... seq_len d_model"]: ...


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        rope: RoPE | None = None,
        pre_norm: bool = True,
    ) -> None:
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, num_heads, device, dtype, rope)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.pre_norm = pre_norm

    @override
    #@jt.jaxtyped(typechecker=typechecker)
    def forward(self, x: jt.Float[torch.Tensor, "... d_model"]) -> jt.Float[torch.Tensor, "... d_model"]:
        if self.pre_norm:
            x_orig = x
            x = self.ln1(x)
            x = self.attn(x)
            x = x + x_orig
            x_orig = x
            x = self.ln2(x)
            x = self.ffn(x)
            x = x + x_orig
        else:
            x_orig = x
            x = self.attn(x)
            x = self.ln1(x + x_orig)
            x_orig = x
            x = self.ffn(x)
            x = self.ln2(x + x_orig)
        return x

    if typing.TYPE_CHECKING:

        @override
        def __call__(self, x: jt.Float[torch.Tensor, "... d_model"]) -> jt.Float[torch.Tensor, "... d_model"]: ...


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float | None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        pre_norm: bool = True,
    ) -> None:
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        if rope_theta is not None:
            self.rope = RoPE(rope_theta, d_model // num_heads, context_length, device)
        else:
            self.rope = None
        self.layers = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, device, dtype, self.rope, pre_norm) for _ in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    @override
    #@jt.jaxtyped(typechecker=typechecker)
    def forward(
        self, in_indices: jt.Int[torch.Tensor, " batch_size sequence_length"]
    ) -> jt.Float[torch.Tensor, " batch_size sequence_length vocab_size"]:
        x = self.token_embeddings(in_indices)
        for layer in self.layers:
            x = typing.cast(TransformerBlock, layer)(x)
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x

    if typing.TYPE_CHECKING:

        @override
        def __call__(
            self, in_indices: jt.Int[torch.Tensor, " batch_size sequence_length"]
        ) -> jt.Float[torch.Tensor, " batch_size sequence_length vocab_size"]: ...


#@jt.jaxtyped(typechecker=typechecker)
def cross_entropy(
    logits: jt.Float[torch.Tensor, "... num_classes"], targets: jt.Int[torch.Tensor, "..."]
) -> jt.Float[torch.Tensor, ""]:
    x_max: jt.Float[torch.Tensor, "... num_classes"] = logits - logits.max(dim=-1, keepdim=True)[0]
    exp = torch.exp(x_max)
    return torch.mean(-torch.gather(x_max, -1, targets.unsqueeze(-1)) + torch.log(exp.sum(dim=-1, keepdim=True)))


class SGD(torch.optim.Optimizer):
    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]  # Get state associated with p.
                t = state.get("t", 0)  # Get iteration number from the state, or 0.
                grad = p.grad.data  # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad  # Update weight tensor in-place.
                state["t"] = t + 1  # Increment iteration number
        return loss


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: ParamsT,
        lr: float,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr, "betas": betas, "weight_decay": weight_decay, "eps": eps}
        super().__init__(params, defaults)

        for group in self.param_groups:
            if not isinstance(group["lr"], torch.Tensor):
                group["lr"] = torch.tensor(group["lr"], dtype=torch.float32, device=group["params"][0].device)

    @overload
    def step(self, closure: None = None) -> None: ...
    @overload
    def step(self, closure: Callable[[], float]) -> float: ...
    @override
    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # Get the learning rate.
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad # Get the gradient of loss with respect to p.
                state = self.state[p]  # Get state associated with p.
                if len(state) == 0:
                    state['m'] = torch.zeros_like(p)
                    state['v'] = torch.zeros_like(p)
                    state['t'] = torch.zeros((), dtype=torch.float32, device=p.device)
                m = state['m']
                v = state['v']
                t = state['t']
                t.add_(1)

                p.mul_(1.0 - lr * weight_decay)  # Apply weight decay
                m.mul_(beta1).add_(grad, alpha=(1-beta1))
                v.mul_(beta2).addcmul_(grad, grad, value=(1-beta2))
                alpha_t = lr * torch.sqrt(1 - beta2**t) / (1 - beta1**t)
                p.sub_(alpha_t * m / (torch.sqrt(v) + eps))
        return loss


def get_lr(t: int, lr_min: float, lr_max: float, t_w: int, t_c: int) -> float:
    if t < t_w:
        return t / t_w * lr_max
    elif t <= t_c:
        return lr_min + (1.0 + math.cos((t - t_w) * math.pi / (t_c - t_w))) * (lr_max - lr_min) / 2.0
    else:
        return lr_min


def clip_gradients(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    eps = 1e-6
    norm = 0.0
    grad_params = []
    for parameter in parameters:
        if parameter.grad is None:
            continue
        norm += parameter.grad.pow(2).sum()
        grad_params.append(parameter)

    norm = math.sqrt(norm)
    if norm < max_l2_norm:
        return

    for parameter in grad_params:
        parameter.grad *= max_l2_norm / (norm + eps)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
) -> None:
    raw_model = getattr(model, "_orig_mod", model)
    dict = {"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration}
    torch.save(dict, out)


def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> int:
    dict = torch.load(src)
    model.load_state_dict(dict["model"])
    if optimizer is not None:
        optimizer.load_state_dict(dict["optimizer"])
    return dict["iteration"]
