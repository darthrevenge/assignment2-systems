import dataclasses
import datetime
import json
import pathlib
import signal
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
import tyro

import wandb
from cs336_basics import data_loader, module


@dataclass
class TrainConfig:
    max_lr: float = 1e-3
    min_lr: float | None = None
    # defaults to 0.1 * max_lr if unset. Cosine schedule is used unless min_lr == max_lr
    clip_grad_norm: float | None = 1.0
    batch_size: int = 32
    num_steps: int | None = None
    # either num_steps or total_token_processed should be set. Default total_token_processed is 327,680,000
    total_token_processed: int | None = None
    # either num_steps or total_token_processed should be set. Default total_token_processed is 327,680,000
    warmup_steps: int | float = 0.1
    # warmup_steps can be int or float as a fraction of num_steps, defaults to 0.1 of num_steps
    decay_steps: int | float = 1.0
    # decay_steps can be int or float as a fraction of num_steps, defaults to num_steps
    checkpoint_dir: str = "checkpoints"
    checkpoint_steps: int | float = 0.05
    # checkpoint_steps can be int or float as a fraction of num_steps, defaults to 0.05 of num_steps
    eval_every_steps: int | float = 0.02
    # eval_every_steps can be int or float as a fraction of num_steps, defaults to 0.02 of num_steps

    eval_batch_size: int = 96
    eval_batches: int = 64
    wandb_log_steps: int = 200
    device: str = "cuda:0"
    dtype: Literal["float32", "bfloat16"] = "bfloat16"

    def __post_init__(self):
        if (self.num_steps is None) and (self.total_token_processed is None):
            self.total_token_processed = 327_680_000
        assert (self.num_steps is None) ^ (self.total_token_processed is None), (
            "either num_steps or total_token_processed should be set"
        )

        if self.min_lr is None:
            self.min_lr = self.max_lr * 0.1


@dataclass
class ModelConfig:
    vocab_size: int = 10_000
    context_length: int = 256
    d_model: int = 512
    d_ff: int = 1344
    rope_theta: float | None = 10_000
    num_layers: int = 4
    num_heads: int = 16
    post_norm: bool = False


@dataclass
class OptimizerConfig:
    optimizer: str = "AdamW"
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.1
    apply_weight_decay_on_rmsnorm: bool = False

    def __post_init__(self) -> None:
        assert self.optimizer == "AdamW", "Only AdamW is supported."


@dataclass
class DataConfig:
    train_path: str
    eval_path: str


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    notes: str = ""
    tags: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.train.num_steps is None:
            assert self.train.total_token_processed is not None, (
                "either num_steps or total_token_processed should be set"
            )
            self.train.num_steps = self.train.total_token_processed // (
                self.train.batch_size * self.model.context_length
            )
        if isinstance(self.train.decay_steps, float):
            assert 0.0 < self.train.decay_steps <= 1.0, "decay_steps if float, must ∈ (0.0; 1.0]"
            self.train.decay_steps = max(int(self.train.decay_steps * self.train.num_steps), 1)
        if isinstance(self.train.warmup_steps, float):
            assert 0.0 <= self.train.warmup_steps <= 1.0, "warmup_steps if float, must ∈ [0.0; 1.0]"
            self.train.warmup_steps = int(self.train.warmup_steps * self.train.num_steps)
        if isinstance(self.train.checkpoint_steps, float):
            assert 0.0 < self.train.checkpoint_steps <= 1.0, "checkpoint_steps if float, must ∈ (0.0; 1.0]"
            self.train.checkpoint_steps = max(int(self.train.checkpoint_steps * self.train.num_steps), 1)
        if isinstance(self.train.eval_every_steps, float):
            assert 0.0 < self.train.eval_every_steps <= 1.0, "eval_every_steps if float, must ∈ (0.0; 1.0]"
            self.train.eval_every_steps = max(int(self.train.eval_every_steps * self.train.num_steps), 1)


def main(cfg: Config) -> None:
    tags = cfg.tags.copy()
    if "owt" in cfg.data.train_path.lower():
        tags.append("dataset-owt")
        assert cfg.model.vocab_size == 32000, "Owt is pre-tokenized with vocab size 32000"
    elif "tiny" in cfg.data.train_path.lower():
        tags.append("dataset-tiny")
        assert cfg.model.vocab_size == 10000, "TinyStories is pre-tokenized with vocab size 10000"

    base_dir = pathlib.Path(cfg.train.checkpoint_dir)
    base_dir.mkdir(exist_ok=True)  # Creates "checkpoints" if missing, ignores if existing
    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = base_dir / timestamp
    run_dir.mkdir(exist_ok=False)  # Raises FileExistsError if it already exists
    print(f"Created: {run_dir}")
    with open(run_dir / "config.json", "w") as f:
        json.dump(dataclasses.asdict(cfg), f)
    print("Config:")
    print(json.dumps(dataclasses.asdict(cfg), indent=4))

    model = module.TransformerLM(
        vocab_size=cfg.model.vocab_size,
        context_length=cfg.model.context_length,
        num_layers=cfg.model.num_layers,
        d_model=cfg.model.d_model,
        num_heads=cfg.model.num_heads,
        d_ff=cfg.model.d_ff,
        rope_theta=cfg.model.rope_theta,
        device=torch.device(cfg.train.device),
        dtype=torch.float32,
        pre_norm = not cfg.model.post_norm,
    ).to(torch.device(cfg.train.device))
    model = torch.compile(model)
    cross_entropy = torch.compile(module.cross_entropy)

    if cfg.optimizer.apply_weight_decay_on_rmsnorm:
        parameters = model.parameters()
    else:
        parameters = [
            {
                "params": [param for param in model.parameters() if param.ndim > 1],
            },
            {
                "params": [param for param in model.parameters() if param.ndim <= 1],
                "weight_decay": 0.0,
            },
        ]
    optimizer = module.AdamW(
        parameters,
        lr=cfg.train.min_lr,
        betas=(cfg.optimizer.beta1, cfg.optimizer.beta2),
        weight_decay=cfg.optimizer.weight_decay,
    )
    compiled_step = torch.compile(optimizer.step)
    train_data = np.memmap(cfg.data.train_path, dtype=np.uint16, mode="r")
    eval_data = np.memmap(cfg.data.eval_path, dtype=np.uint16, mode="r")

    run = wandb.init(name=timestamp, config=dataclasses.asdict(cfg), notes=cfg.notes, tags=tags)

    stop_requested = False

    def handle_sigint(signum, frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print("\n[Ctrl-C detected] Finishing current step before prompting...")

    signal.signal(signal.SIGINT, handle_sigint)

    def _eval(step: int):
        np_rng = np.random.default_rng(43)
        _ = model.eval()
        with torch.no_grad():
            eval_loss = torch.zeros((), device=cfg.train.device)
            for _ in range(cfg.train.eval_batches):
                inputs, targets = data_loader.get_batch(
                    eval_data, cfg.train.eval_batch_size, cfg.model.context_length, cfg.train.device, rng=np_rng
                )
                with torch.autocast(
                    device_type=torch.device(cfg.train.device).type,
                    dtype=torch.bfloat16,
                    enabled=cfg.train.dtype == "bfloat16",
                ):
                    logits = model(inputs)
                    eval_loss += cross_entropy(logits, targets)
            wandb.log(
                {
                    "eval/loss": eval_loss.item() / cfg.train.eval_batches,
                    "perf/time_m": (datetime.datetime.now() - start_time).total_seconds() / 60.0,
                    "train/total_token_processed" : step * cfg.train.batch_size * cfg.model.context_length,
                },
                step=step,
            )
        _ = model.train()

    _eval(0)

    for step in range(1, cfg.train.num_steps + 1):
        lr = module.get_lr(step, cfg.train.min_lr, cfg.train.max_lr, cfg.train.warmup_steps, cfg.train.decay_steps)
        for group in optimizer.param_groups:
            group["lr"].fill_(lr)

        optimizer.zero_grad()
        inputs, targets = data_loader.get_batch(
            train_data, cfg.train.batch_size, cfg.model.context_length, cfg.train.device
        )
        with torch.autocast(
            device_type=torch.device(cfg.train.device).type, dtype=torch.bfloat16, enabled=cfg.train.dtype == "bfloat16"
        ):
            logits = model(inputs)
            train_loss = cross_entropy(logits, targets)
        train_loss.backward()
        if cfg.train.clip_grad_norm is not None:
            module.clip_gradients(model.parameters(), max_l2_norm=cfg.train.clip_grad_norm)
        compiled_step()

        if step % cfg.train.wandb_log_steps == 0:
            wandb.log(
                {
                    "train/loss": train_loss.item(),
                    "train/lr": lr,
                    "train/total_token_processed" : step * cfg.train.batch_size * cfg.model.context_length,
                    "perf/time_m": (datetime.datetime.now() - start_time).total_seconds() / 60.0,
                },
                step=step,
            )
        if step % cfg.train.eval_every_steps == 0:
            _eval(step)

        if step % cfg.train.checkpoint_steps == 0:
            module.save_checkpoint(model, optimizer, step, run_dir / f"checkpoint_{step}.pth")

        if stop_requested:
            try:
                ans = input("Stop training? [y = save & exit / q = exit without saving / N = resume]: ").strip().lower()
            except EOFError:
                ans = "y"

            if ans in ("y", "yes"):
                print(f"Saving checkpoint at step {step}...")
                module.save_checkpoint(model, optimizer, step, run_dir / f"checkpoint_{step}_interrupted.pth")
                run.finish()
                return
            elif ans == "q":
                print("Stopping without saving.")
                run.finish()
                return
            else:
                print("Resuming training...")
                stop_requested = False

    module.save_checkpoint(model, optimizer, step, run_dir / f"checkpoint_{step}_final.pth")
    run.finish()


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    main(cfg)
