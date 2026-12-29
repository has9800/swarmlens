"""Check strided communication and moments against independent NumPy references."""

import numpy as np
import pytest
import torch

from swarmlens.distributed import Worker, aggregate, exchange, workers


def test_local_moments_and_zero_variance():
    x = torch.tensor([[10**9 + 1.0, 42.0], [10**9 - 1.0, 42.0], [10**9, 42.0]], dtype=torch.float64)
    n, mu, sd = aggregate(x)
    assert n == len(x)
    np.testing.assert_allclose(mu, x.numpy().mean(axis=0))
    np.testing.assert_allclose(sd, x.numpy().std(axis=0))
    with pytest.raises(ValueError):
        aggregate(x * float("nan"))
    with pytest.raises(ValueError):
        aggregate(torch.empty(0, 2))


def test_partitions_cover_the_population():
    for n in [5, 8, 17]:
        ranks = [Worker(i, 3) for i in range(3)]
        ids = torch.cat([w.ids(n) for w in ranks])
        assert ids.sort().values.tolist() == list(range(n))
    with pytest.raises(ValueError):
        exchange(torch.tensor([1, 0]), 3)
    np.testing.assert_array_equal(exchange(torch.tensor([1, 0]), 2), [1, 0])


def test_incompatible_backends_fail_closed():
    with pytest.raises(ValueError):
        with workers("nccl", "cpu"):
            pass
    with pytest.raises(ValueError):
        with workers("gloo", "cuda"):
            pass
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            with workers("nccl", "auto"):
                pass
