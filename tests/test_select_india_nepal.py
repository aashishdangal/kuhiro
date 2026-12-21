"""Frame selection for the India/Nepal warm-up subset (D104)."""
import numpy as np

from src.ingest.select_india_nepal import farthest_points, sharpness


def test_sharpness_prefers_edges_over_blur():
    rng = np.random.default_rng(0)
    crisp = rng.integers(0, 255, (32, 32)).astype(np.float32)
    flat = np.full((32, 32), 128, dtype=np.float32)
    assert sharpness(crisp) > sharpness(flat) == 0.0


def test_farthest_points_starts_sharpest_and_skips_near_copies():
    a = np.zeros(64, dtype=bool)
    near_a = a.copy(); near_a[0] = True                 # 1 bit from a
    b = np.ones(64, dtype=bool)                          # 64 bits from a
    hashes = np.array([a, near_a, b])
    assert farthest_points(hashes, [0, 1, 2], 2) == [0, 2]


def test_farthest_points_never_exceeds_what_exists():
    hashes = np.zeros((2, 64), dtype=bool)
    assert len(farthest_points(hashes, [0, 1], 5)) == 2
