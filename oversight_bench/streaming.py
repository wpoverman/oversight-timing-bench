"""Small durable episode journal shared by corpus evaluators.

Completed episodes are committed individually. An interrupted episode is retried;
no per-step checkpoint or multi-worker scheduling is implied by resume.
"""

import json
import os
import sqlite3
import tempfile
from pathlib import Path

from .schema import canonical


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(canonical(value) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class EpisodeJournal:
    def __init__(self, out, settings, resume=False):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / "episodes.sqlite3"
        if path.exists() != resume:
            raise ValueError(
                "Use --resume for an existing run; use a new output directory for a new run"
            )
        self.db = sqlite3.connect(path)
        try:
            self.db.execute("PRAGMA synchronous=FULL")
            if not resume:
                with self.db:
                    self.db.execute("CREATE TABLE settings (value TEXT NOT NULL)")
                    self.db.execute("INSERT INTO settings VALUES (?)", (canonical(settings),))
                    self.db.execute(
                        "CREATE TABLE episodes (id TEXT PRIMARY KEY, ordinal INTEGER UNIQUE, result TEXT NOT NULL)"
                    )
            stored = self.db.execute("SELECT value FROM settings").fetchone()
            if stored is None or stored[0] != canonical(settings):
                raise ValueError(
                    "Resume settings, implementation, or corpus fingerprint differ from the original run"
                )
            atomic_json(self.out / "settings.json", settings)
        except BaseException:
            self.db.close()
            raise

    def contains(self, episode_id):
        return (
            self.db.execute("SELECT 1 FROM episodes WHERE id=?", (episode_id,)).fetchone()
            is not None
        )

    def append(self, row):
        with self.db:
            self.db.execute(
                "INSERT INTO episodes VALUES (?, ?, ?)",
                (row["episode_id"], row["ordinal"], canonical(row)),
            )

    def rows(self):
        for (value,) in self.db.execute("SELECT result FROM episodes ORDER BY ordinal"):
            yield json.loads(value)

    def export(self):
        path = self.out / "episodes.jsonl"
        temporary = path.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for row in self.rows():
                handle.write(canonical(row) + "\n")
        temporary.replace(path)

    def close(self):
        self.db.close()
