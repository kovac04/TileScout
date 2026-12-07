"""Configuration filtering and rejection diagnostics."""

from collections import Counter

from tilescout.legality.scratchpad import scratchpad_bytes


def ceildiv(value, tile):
    return (value + tile - 1) // tile


def rejection(problem, config, budget):
    bm, bn, bk = config.block_m, config.block_n, config.block_k
    if min(problem.m, problem.n, problem.k, problem.batch, problem.heads) < 1:
        return "empty_problem"
    if any(type(tile) is not int or tile not in (16, 32, 64, 128) for tile in (bm, bn, bk)):
        return "tile_size"
    if config.num_warps not in (4, 8) or config.num_stages not in (1, 2, 3):
        return "launch_settings"
    if config.load_style != ("single" if config.num_stages == 1 else "pipelined"):
        return "load_style"
    if problem.kernel == "attention":
        if bk != problem.k or config.traversal != "row_major":
            return "launch_grid"
        grid = (ceildiv(problem.m, bm), problem.batch * problem.heads)
    else:
        if config.traversal not in ("column_major", "row_major", "grouped"):
            return "launch_grid"
        grid = (ceildiv(problem.m, bm) * ceildiv(problem.n, bn), 1)
    if grid[0] > 2**31 - 1 or grid[1] > 65535:
        return "launch_grid"
    if scratchpad_bytes(problem, config) > budget:
        return "scratchpad_budget"
    return None


def filter_configs(problem, configs, budget):
    accepted, counts = [], Counter()
    for config in configs:
        reason = rejection(problem, config, budget)
        if reason is None:
            accepted.append(config)
        else:
            counts[reason] += 1
    return accepted, dict(counts)
