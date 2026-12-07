"""Problem and kernel configuration records."""

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Config:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    traversal: str = "column_major"
    load_style: str = "pipelined"

    def launch(self, kernel):
        options = dict(block_m=self.block_m, block_n=self.block_n,
                       num_warps=self.num_warps, num_stages=self.num_stages)
        if kernel == "gemm":
            options.update(block_k=self.block_k, traversal=self.traversal)
        return options


@dataclass(frozen=True)
class Problem:
    kernel: str
    m: int
    n: int
    k: int
    dtype: str
    strides: tuple[tuple[int, ...], ...]
    batch: int = 1
    heads: int = 1
    kv_heads: int = 1
    causal: bool = False
    scale: float | None = None

    @classmethod
    def from_tensors(cls, kernel, tensors, *, causal=False, scale=None):
        a, b, *_ = tensors
        dtype = str(a.dtype).split(".")[-1]
        strides = tuple(tuple(t.stride()) for t in tensors)
        if kernel == "gemm" and len(tensors) == 2:
            return cls(kernel, a.shape[0], b.shape[1], a.shape[1], dtype, strides)
        if kernel == "attention" and len(tensors) == 3:
            batch, heads, m, width = a.shape
            return cls(kernel, m, b.shape[-2], width, dtype, strides, batch,
                       heads, b.shape[1], causal, scale)
        raise ValueError("expected gemm(a,b) or attention(q,k,v)")

    @property
    def itemsize(self):
        return {"float16": 2, "bfloat16": 2, "float32": 4}[self.dtype]
