"""SQLite storage and cache invalidation."""

from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path
import sqlite3

from tilescout.space.config import Config


class TuningCache:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS winners_v1 (
                key TEXT PRIMARY KEY, identity TEXT NOT NULL,
                config TEXT NOT NULL, time_us REAL NOT NULL CHECK(time_us > 0)
            )""")

    def get(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT config, time_us FROM winners_v1 WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            value = Config(**json.loads(row[0]))
            return (value, row[1]) if math.isfinite(row[1]) and row[1] > 0 else None
        except (TypeError, ValueError):
            return None

    def put(self, key, identity, config, time_us):
        if not math.isfinite(time_us) or time_us <= 0:
            raise ValueError("time must be positive and finite")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO winners_v1 VALUES (?, ?, ?, ?)",
                       (key, identity, json.dumps(asdict(config)), time_us))

    def rows(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT identity, config, time_us FROM winners_v1 ORDER BY key").fetchall()
