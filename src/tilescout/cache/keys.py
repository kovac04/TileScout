"""Problem and environment cache identities."""

from dataclasses import asdict
import hashlib
import json


def cache_key(problem, environment, configs, budget, model, top_k):
    payload = dict(version=2, problem=asdict(problem), environment=environment,
                   configs=[asdict(c) for c in configs], budget=budget,
                   model=asdict(model), top_k=top_k)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest(), encoded
