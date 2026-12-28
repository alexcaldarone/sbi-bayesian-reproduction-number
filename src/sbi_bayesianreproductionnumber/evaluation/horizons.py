"""Batch sizes used in the five-horizon experiment."""


def sample_batch(horizon: int) -> int:
    for limit, size in [(100, 128), (200, 64), (308, 32), (400, 16), (500, 8)]:
        if horizon <= limit:
            return size
    raise ValueError("No paper batch size for T > 500")
