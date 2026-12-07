import os

_CANONICAL_BATCH_SIZE_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512)

# Opt-in (NANOVLLM_FINE_BUCKETS=1): extra sizes between the canonical ones, so a batch is padded
# less (35 requests run as 40 instead of 64). Output is unchanged; startup captures more CUDA graphs.
_FINE_BATCH_SIZE_BUCKETS = (
    1,
    2,
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    144,
    160,
    176,
    192,
    224,
    256,
    320,
    384,
    448,
    512,
)


def make_batch_size_buckets(max_batch_size: int | None) -> tuple[int, ...]:
    """Build the shared CUDA Graph and streaming VAE batch-size buckets."""
    if max_batch_size is None:
        return ()
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be positive")

    is_fine = os.environ.get("NANOVLLM_FINE_BUCKETS") == "1"
    canonical = _FINE_BATCH_SIZE_BUCKETS if is_fine else _CANONICAL_BATCH_SIZE_BUCKETS
    buckets = [size for size in canonical if size < max_batch_size]
    buckets.append(max_batch_size)
    return tuple(buckets)


__all__ = ["make_batch_size_buckets"]
