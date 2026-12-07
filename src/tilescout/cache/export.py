"""JSON export of layout-specific costs."""

import json
from pathlib import Path


def export_costs(cache, path):
    rows = []
    for identity, config, time_us in cache.rows():
        key = json.loads(identity)
        del key["configs"]
        rows.append(dict(identity=key, config=json.loads(config), time_us=time_us))
    Path(path).write_text(json.dumps(rows, indent=2) + "\n")
