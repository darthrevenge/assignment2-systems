import enum
from re import M
import statistics
import cs336_basics
import torch
from torch import nn, optim
from typing import Callable, Final, Literal
import pandas as pd
import timeit
import json
import datetime
from immutabledict import immutabledict
import cs336_basics_my
from dataclasses import dataclass, field
from cs336_basics_my import train as my_train
from cs336_basics_my import module as my_module
import tyro

class BenchMode(enum.StrEnum):
    FORWARD = enum.auto()
    FWD_AND_BWD = enum.auto()
    F_B_AND_OPT = enum.auto()

class ModelSize(enum.StrEnum):
    SMALL = enum.auto()
    MEDIUM = enum.auto()
    LARGE = enum.auto()
    XL = enum.auto()
    TENB = '10B'

MODEL_SIZES: Final = immutabledict({
    ModelSize.SMALL : my_train.ModelConfig(d_model=768, d_ff=3072, num_layers=12, num_heads=12, context_length=512),
    ModelSize.MEDIUM : my_train.ModelConfig(d_model=1024, d_ff=4096, num_layers=24, num_heads=16, context_length=512),
    ModelSize.LARGE : my_train.ModelConfig(d_model=1280, d_ff=5120, num_layers=36, num_heads=20, context_length=512),
    ModelSize.XL : my_train.ModelConfig(d_model=2560, d_ff=10240, num_layers=32, num_heads=32, context_length=512),
    ModelSize.TENB : my_train.ModelConfig(d_model=4608, d_ff=12288, num_layers=50, num_heads=36, context_length=512),
}
)




def benchmark_one_model(
    mode: BenchMode,
    config: my_train.ModelConfig,
    compile: bool = True,
    device=torch.device("cuda:0"),
    model_dtype: torch.dtype = torch.float32,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
    batch_size: int = 4,
    warmup_steps: int = 5,
    steps: int = 10,
    model_size: ModelSize = ModelSize.SMALL,
    experiment_name: str = ''
) -> dict[str, float | int | str | bool | None]:
    model = my_module.TransformerLM(
        vocab_size=config.vocab_size,
        context_length=config.context_length,
        d_model=config.d_model,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
        num_layers=config.num_layers,
        device=device,
        dtype=model_dtype,
        pre_norm=not config.post_norm,
        rope_theta=config.rope_theta,
    ).to(device)

    if mode == BenchMode.FORWARD:
        model.eval()
    else:
        model.train()
    if compile:
        model = torch.compile(model)

    optimizer = my_module.AdamW(model.parameters(), 1e-3)
    optimizer_step = torch.compile(optimizer.step) if compile else optimizer.step
    cross_entropy = torch.compile(my_module.cross_entropy) if compile else my_module.cross_entropy
    
    rng = torch.Generator(device="cuda")  # match the target device
    rng.manual_seed(42)

    batch = torch.randint(0, config.vocab_size, (batch_size, config.context_length), generator=rng, device=device, dtype=torch.int64)
    target = torch.randint(0, config.vocab_size, (batch_size, config.context_length), generator=rng, device=device, dtype=torch.int64)
    device_type = torch.device(device).type

    if mode == BenchMode.FORWARD:
        def run():
            with torch.inference_mode():
                with torch.autocast(device_type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    _ = model(batch)
            torch.cuda.synchronize()

    elif mode == BenchMode.FWD_AND_BWD:
        def run():
            with torch.autocast(device_type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                pred = model(batch)
                loss = cross_entropy(pred, target)
            loss.backward()
            torch.cuda.synchronize()
    elif mode == BenchMode.F_B_AND_OPT:
        def run():
            with torch.autocast(device_type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                optimizer.zero_grad()
                pred = model(batch)
                loss = cross_entropy(pred, target)
            loss.backward()
            optimizer_step()
            torch.cuda.synchronize()
    else:
        raise ValueError("Invalid mode")

    for _ in range(warmup_steps):
        run()

    times = timeit.repeat(run, number=1, repeat=steps)
    mean = statistics.mean(times)
    stddev = statistics.stdev(times)

    return {
        "mode": mode.name,
        "compile": compile,
        "device": str(device),
        "model_dtype": str(model_dtype),
        "autocast_dtype": str(autocast_dtype),
        "batch_size": batch_size,
        "warmup_steps": warmup_steps,
        "steps": steps,
        "time_mean": mean,
        "time_std": stddev,
        "model_size": model_size.name,
        "experiment_name": experiment_name,
        "timestamp" : datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "gpu_info": f"{torch.cuda.device_count()}x{torch.cuda.get_device_name()}",
    }


@dataclass
class BenchConfig:
    model_size: ModelSize
    mode: BenchMode = BenchMode.F_B_AND_OPT
    device: str = "cuda:0"
    model_dtype: Literal["float32", "bfloat16"] = "float32"
    autocast_dtype: Literal["float16", "bfloat16"] | None = "bfloat16"
    batch_size: int = 4
    warmup_steps: int = 5
    steps: int = 10
    compile: bool = True

def main(cfg: BenchConfig):
    result = benchmark_one_model(cfg.mode, MODEL_SIZES[cfg.model_size], cfg.compile, torch.device(cfg.device), getattr(torch, cfg.model_dtype), getattr(torch, cfg.autocast_dtype) if cfg.autocast_dtype else None, cfg.batch_size, cfg.warmup_steps, cfg.steps, cfg.model_size)

    with open("benchmarks.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print (result)

if __name__ == "__main__":
    cfg = tyro.cli(BenchConfig, config=[tyro.conf.EnumChoicesFromValues,])
    main(cfg)

