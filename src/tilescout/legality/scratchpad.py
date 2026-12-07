"""Scratchpad buffer footprint estimates."""


def scratchpad_bytes(problem, config):
    if problem.kernel == "gemm":
        operands = (config.block_m + config.block_n) * config.block_k * config.num_stages
    else:
        # Q stays resident; each modeled pipeline stage adds a K and V tile.
        operands = (config.block_m + 2 * config.block_n * config.num_stages) * problem.k
    return operands * problem.itemsize
