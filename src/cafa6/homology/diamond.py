"""DIAMOND wrapper: database over an explicit protein list, search, time and peak RAM."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

COLUMNS = ["query", "subject", "pident", "bitscore", "evalue", "qcovhsp", "scovhsp"]
_OUTFMT = ["qseqid", "sseqid", "pident", "bitscore", "evalue", "qcovhsp", "scovhsp"]


def _write_fasta(path: Path, seqs: Mapping[str, str], ids: Sequence[str]) -> None:
    with open(path, "w") as fh:
        for i in ids:
            fh.write(f">{i}\n{seqs[i]}\n")


def _vm_hwm_kb(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


class DiamondSearcher:
    """DIAMOND database containing exactly `database_proteins` (and nothing else).

    For validation fold k the caller passes only proteins of the other folds, so a query can
    never find itself or any protein of its own fold.  `stats` accumulates wall seconds and the
    peak resident memory (MB, per child process, max over runs) of makedb and blastp.
    """

    def __init__(self, sequences: Mapping[str, str], database_proteins: Sequence[str], workdir,
                 threads: int = 4, sensitivity: str = "--sensitive", evalue: float = 1e-3,
                 max_targets: int = 50, block_size: float = 1.0, index_chunks: int = 4):
        self.sequences = sequences
        self.database_proteins = list(database_proteins)
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.threads, self.sensitivity, self.evalue = threads, sensitivity, evalue
        self.max_targets, self.block_size, self.index_chunks = max_targets, block_size, index_chunks
        self.stats = {"seconds": 0.0, "peak_rss_mb": 0.0, "makedb_seconds": 0.0, "search_seconds": 0.0,
                      "queries": 0}
        fasta = self.workdir / "db.fasta"
        _write_fasta(fasta, sequences, self.database_proteins)
        self._run(["diamond", "makedb", "--in", str(fasta), "-d", str(self.workdir / "db"),
                   "--threads", str(threads), "--quiet"], "makedb_seconds")

    def _run(self, cmd: list[str], key: str, timeout: float | None = None) -> None:
        """Run `cmd`, sampling its peak memory.  The child is killed if `timeout` seconds pass
        or if anything (e.g. KeyboardInterrupt) interrupts the wait; a timeout raises TimeoutError."""
        t0 = time.time()
        errfile = self.workdir / "stderr.txt"
        peak_kb = 0
        with open(errfile, "w") as err_fh:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_fh)
            try:
                # Sample VmHWM of the diamond process itself.  (ru_maxrss of a forked child inherits the
                # parent's high-water mark, which would overstate diamond's memory.)
                while proc.poll() is None:
                    if timeout is not None and time.time() - t0 > timeout:
                        raise TimeoutError(f"{cmd[0]} {cmd[1]} exceeded {timeout} s and was killed")
                    peak_kb = max(peak_kb, _vm_hwm_kb(proc.pid))
                    time.sleep(0.1)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        dt = time.time() - t0
        self.stats[key] += dt
        self.stats["seconds"] += dt
        self.stats["peak_rss_mb"] = max(self.stats["peak_rss_mb"], peak_kb / 1024.0)
        if proc.returncode != 0:
            raise RuntimeError(f"diamond failed ({cmd[1]}): {errfile.read_text()[-500:]}")

    def search(self, queries: Sequence[str]) -> pd.DataFrame:
        """Hits of `queries` (ids with sequences) against the database."""
        if not len(queries):
            return pd.DataFrame(columns=COLUMNS)
        qf, out = self.workdir / "queries.fasta", self.workdir / "hits.tsv"
        _write_fasta(qf, self.sequences, list(queries))
        if out.exists():
            out.unlink()
        cmd = ["diamond", "blastp", "-q", str(qf), "-d", str(self.workdir / "db"), "-o", str(out),
               "--outfmt", "6", *_OUTFMT, self.sensitivity, "-e", str(self.evalue),
               "-k", str(self.max_targets), "--threads", str(self.threads),
               "-b", str(self.block_size), "-c", str(self.index_chunks), "--quiet"]
        self._run(cmd, "search_seconds")
        self.stats["queries"] += len(queries)
        if not out.exists() or out.stat().st_size == 0:
            return pd.DataFrame(columns=COLUMNS)
        return pd.read_csv(out, sep="\t", names=COLUMNS)
