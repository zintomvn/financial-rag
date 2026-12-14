"""Atomic query-pair checkpoints; JSONL files remain the replay format."""

from contextlib import contextmanager
from pathlib import Path
import os

from src.core.serde import digest, read_json, write_json


class EvaluationPaused(Exception):
    pass


@contextmanager
def session_lock(session: Path):
    """The OS releases this lock even when the process is killed."""
    with (session / '.measure.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError('This evaluation session is already in use') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def select_queries(queries, samples, seed):
    if samples is None:
        return queries
    if not 1 <= samples <= len(queries):
        raise ValueError(f"samples must be between 1 and {len(queries)}")
    return sorted(queries, key=lambda q: (digest([seed, q.query_id]), q.query_id))[:samples]


def save_pair(path: Path, spec: dict, config_id: str, rows: list, responses: list):
    payload = {"spec": spec, "config_id": config_id, "rows": rows, "responses": responses}
    write_json(path, {"payload": payload, "sha256": digest(payload)})


def load_pairs(path: Path, spec: dict, config_id: str, order: list):
    pairs = []
    for position, file in enumerate(sorted(path.glob('*.json'))):
        if file.name != f"{position:06d}.json" or position >= len(order):
            raise ValueError("Checkpoint sequence is incomplete or unexpected")
        envelope = read_json(file)
        payload = envelope["payload"]
        if envelope["sha256"] != digest(payload) or digest(payload["spec"]) != digest(spec) or payload["config_id"] != config_id:
            raise ValueError("Checkpoint hash or experiment identity differs")
        rows, responses = payload["rows"], payload["responses"]
        shift = (position + spec["run_id"]) % len(spec["variants"])
        variants = list(spec["variants"])[shift:] + list(spec["variants"])[:shift]
        expected = [(order[position].query_id, variant) for variant in variants]
        if ([(r["query_id"], r["variant"]) for r in rows] != expected
                or [(r["query_id"], r["variant"]) for r in responses] != expected
                or any(r["order_index"] != position for r in rows)
                or len({r["candidate_fingerprint"] for r in rows}) != 1):
            raise ValueError("Checkpoint does not contain one aligned, complete query pair")
        pairs.append((rows, responses))
    return pairs
