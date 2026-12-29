"""Telemetry sources for the live monitor.

``ReplaySource`` plays a preprocessed ESA-ADB CSV (e.g. Mission1
``84_months.test.csv``, 7.3 GB) as if it were arriving live. It never loads
the file whole: a one-off scan records the byte offset of every
``BLOCK_ROWS``-th row (cached next to the monitor database), so reading from
any date is a seek plus a short parse.

A real feed (SUPARCO) only needs the same three methods: ``n_rows``,
``row_for_timestamp`` and ``read``.
"""
from __future__ import annotations

import bisect
import io
import json
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

BLOCK_ROWS = 2880          # one Mission1 day at 30 s
_SCAN_BYTES = 64 * 1024 * 1024


class ReplaySource:
    def __init__(self, csv_path: Path, columns: List[str], cache_dir: Path,
                 progress: Optional[Callable[[str], None]] = None):
        self.csv_path = Path(csv_path)
        self.columns = list(columns)
        self.cache_dir = Path(cache_dir)
        self._progress = progress or (lambda msg: None)
        with self.csv_path.open("rb") as fh:
            self._header = fh.readline().decode("utf-8").rstrip("\r\n").split(",")
        if self._header[0] != "timestamp":
            raise ValueError(f"{self.csv_path} must start with a 'timestamp' column")
        missing = [c for c in self.columns if c not in self._header]
        if missing:
            raise ValueError(f"{self.csv_path} lacks {len(missing)} model inputs, e.g. {missing[:5]}")
        self._usecols = [0] + [self._header.index(c) for c in self.columns]
        self._offsets, self._block_ts, self.n_rows = self._load_index()

    # -- index ------------------------------------------------------------

    def _index_path(self) -> Path:
        st = self.csv_path.stat()
        return self.cache_dir / f"stream_index_{self.csv_path.stem}_{st.st_size}_{int(st.st_mtime)}.json"

    def _load_index(self):
        path = self._index_path()
        if path.is_file():
            data = json.loads(path.read_text())
            return data["offsets"], [pd.Timestamp(t) for t in data["block_ts"]], data["n_rows"]
        self._progress("Indexing telemetry file (one-off, a few minutes)…")
        offsets, n_rows = self._scan()
        block_ts = []
        with self.csv_path.open("rb") as fh:
            for off in offsets:
                fh.seek(off)
                block_ts.append(fh.read(40).split(b",", 1)[0].decode())
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"offsets": offsets, "block_ts": block_ts, "n_rows": n_rows}))
        return offsets, [pd.Timestamp(t) for t in block_ts], n_rows

    def _scan(self):
        """Byte offset of rows 0, BLOCK_ROWS, 2*BLOCK_ROWS, … and the row count."""
        offsets: List[int] = []
        line_no = -1            # header is line -1; data row k is line k
        pos = 0
        last_byte = b"\n"
        with self.csv_path.open("rb") as fh:
            while True:
                chunk = fh.read(_SCAN_BYTES)
                if not chunk:
                    break
                nl = np.flatnonzero(np.frombuffer(chunk, dtype=np.uint8) == 10)
                # row number of the line that starts right after each newline
                starts_row = line_no + np.arange(1, len(nl) + 1)
                hit = (starts_row % BLOCK_ROWS == 0)
                for i in np.flatnonzero(hit):
                    offsets.append(int(pos + nl[i] + 1))
                line_no += len(nl)
                pos += len(chunk)
                last_byte = chunk[-1:]
        n_rows = line_no + (0 if last_byte == b"\n" else 1)
        # The last offset may point at EOF (file ends with a newline).
        offsets = [o for o in offsets if o < pos]
        offsets.insert(0, self._first_row_offset())
        offsets = sorted(set(offsets))
        return offsets, n_rows

    def _first_row_offset(self) -> int:
        with self.csv_path.open("rb") as fh:
            fh.readline()
            return fh.tell()

    # -- reading ----------------------------------------------------------

    @property
    def start_ts(self) -> pd.Timestamp:
        return self._block_ts[0]

    def row_for_timestamp(self, ts) -> int:
        """First row at or after ``ts`` (clamped to the file)."""
        ts = pd.Timestamp(ts)
        b = max(0, bisect.bisect_right(self._block_ts, ts) - 1)
        frame = self._read_block_rows(b * BLOCK_ROWS, BLOCK_ROWS + 1)
        pos = int(np.searchsorted(frame.index.values, np.datetime64(ts), side="left"))
        return min(b * BLOCK_ROWS + pos, self.n_rows)

    def read(self, start_row: int, n: int) -> pd.DataFrame:
        """Rows [start_row, start_row + n), model input columns only."""
        n = max(0, min(n, self.n_rows - start_row))
        if n == 0:
            return pd.DataFrame(columns=self.columns, dtype=np.float32)
        return self._read_block_rows(start_row, n)

    def _read_block_rows(self, start_row: int, n: int) -> pd.DataFrame:
        b = min(start_row // BLOCK_ROWS, len(self._offsets) - 1)
        skip = start_row - b * BLOCK_ROWS
        with self.csv_path.open("rb") as fh:
            fh.seek(self._offsets[b])
            frame = pd.read_csv(
                fh,
                header=None,
                names=self._header,
                usecols=self._usecols,
                skiprows=skip,
                nrows=n,
                index_col=0,
                parse_dates=[0],
                dtype={c: np.float32 for c in self.columns},
                engine="c",
            )
        frame.index.name = "timestamp"
        return frame.loc[:, self.columns]


def read_text_rows(text: str, columns: List[str]) -> pd.DataFrame:
    """Small helper for tests: parse CSV text the same way as ReplaySource."""
    frame = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=[0])
    return frame.loc[:, columns].astype(np.float32)
