import torch

from surrogate.benchmark import benchmark
from surrogate.model import UNetConfig


def test_benchmark_runs_on_cpu():
    config = UNetConfig(base_channels=8, channel_multipliers=(1, 2), blocks_per_level=1,
                        condition_dim=8, checkpoint_levels=1)
    result = benchmark(config, 2, torch.device("cpu"), shape=(16, 64), steps=1)
    assert result["batch_size"] == 2 and result["checkpoint_levels"] == 1
    assert result["seconds_per_step"] > 0 and "peak_memory_gb" not in result
