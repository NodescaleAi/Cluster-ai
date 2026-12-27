"""Conservative disk-space estimate for a small training run."""


def estimate_required_disk_bytes(parameter_count: int, corpus_bytes: int,
                                 reserve_bytes: int = 64 * 1024 * 1024) -> int:
    for name, value in (("parameter_count", parameter_count), ("corpus_bytes", corpus_bytes), ("reserve_bytes", reserve_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    # Float32 weights + two Adam moments + best/final checkpoint copies.
    return parameter_count * 20 + corpus_bytes * 2 + reserve_bytes


def estimate_inference_memory_bytes(model_config: dict, batch_size: int = 1,
                                    dtype_bytes: int = 4) -> int:
    """Conservative float tensor estimate, excluding allocator and Python overhead."""
    if not isinstance(model_config, dict):
        raise ValueError("model_config must be an object")
    names = ("vocab_size", "block_size", "n_embd", "n_head", "n_layer")
    values = [model_config.get(name) for name in names]
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("model_config dimensions must be positive integers")
    vocab, block, embd, heads, layers = values
    if embd % heads:
        raise ValueError("n_embd must be divisible by n_head")
    if type(batch_size) is not int or batch_size < 1 or type(dtype_bytes) is not int or dtype_bytes < 1:
        raise ValueError("batch_size and dtype_bytes must be positive integers")
    parameter_count = 2 * vocab * embd + block * embd + layers * (12 * embd * embd + 13 * embd) + 2 * embd
    weights = parameter_count * dtype_bytes
    attention = batch_size * heads * block * block * layers * dtype_bytes
    activations = batch_size * block * embd * layers * 8 * dtype_bytes
    return weights + attention + activations + (weights + attention + activations) // 4
