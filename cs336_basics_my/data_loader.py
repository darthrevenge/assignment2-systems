import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str, determenistic_start: int | None = None,
    rng: np.random.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    n = dataset.shape[0]
    if rng is not None:
        start = rng.integers(low=0, high=n - context_length, size=(batch_size))
    else:
        start = np.random.randint(n - context_length, size=(batch_size))
    if determenistic_start is not None:
        start[:] = determenistic_start
    idx_in = start[:, None] + np.arange(context_length)
    inp = torch.from_numpy(dataset[idx_in].astype(np.int64)).to(device)
    out = torch.from_numpy(dataset[idx_in + 1].astype(np.int64)).to(device)
    return (inp, out)
