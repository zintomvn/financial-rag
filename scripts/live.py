"""Run the whole study on one Linux CUDA host: services, index, demo, measurement.

    python scripts/live.py up        start Qdrant and the three model services, build the index
    python scripts/live.py demo      show rankings and times for a few test questions
    python scripts/live.py measure   five paired runs of E0, E1 and E2 in one session
    python scripts/live.py down      stop every service

    python scripts/live.py publish FILE.zip   add a downloaded session to results/ (any OS)

Everything listens on loopback, so no API key or tunnel is needed.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.serde import file_hash, read_json, write_json

LIVE = ROOT / "artifacts" / "live"
LOGS = LIVE / "logs"
STATE = LIVE / "state.json"
CONFIG = ROOT / "configs" / "experiment.local.json"
SESSIONS = ROOT / "results" / "financial-news-reranking-v1"
POINTER = ROOT / "results" / "live-session.json"
PORTS = {"embedding": 8000, "bge": 8001, "qwen": 8002}
VARIANTS = ["E0", "E1", "E2"]
LABELS = {"E0": "Dense baseline", "E1": "BGE reranking", "E2": "Qwen reranking"}
QDRANT_URL = "https://github.com/qdrant/qdrant/releases/download/v1.16.2/qdrant-x86_64-unknown-linux-musl.tar.gz"
QDRANT_SHA256 = "26cc11f4fbacfb5b1602d3eb1b6cf8d8edd64c9f152df69e5a82fdc1440341a0"
GPU_FIELDS = "index,name,uuid,driver_version,memory.total,memory.used"


def say(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def responds(url):
    try:
        with urlopen(url, timeout=3) as response:
            return response.status == 200
    except (URLError, OSError):
        return False


def gpu_rows():
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"], text=True)
    return [dict(zip(GPU_FIELDS.split(","), (cell.strip() for cell in line.split(",")), strict=True))
            for line in output.strip().splitlines()]


def gpu_plan(gpus):
    """Both rerankers share one GPU with equal memory, so neither has a better device."""
    if len(gpus) >= 2:
        return {"embedding": ("0", 0.25), "bge": ("1", 0.45), "qwen": ("1", 0.45)}
    if float(gpus[0]["memory.total"]) < 15000:
        raise SystemExit("One GPU needs at least 15 GB for the three services. Use Kaggle GPU T4 x2.")
    return {"embedding": ("0", 0.25), "bge": ("0", 0.33), "qwen": ("0", 0.33)}


def spawn(name, command, state, env=None, cwd=ROOT):
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / f"{name}.txt").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    state["pids"][name] = process.pid
    return process


def wait_ready(name, process, url, minutes=25):
    deadline = time.monotonic() + minutes * 60
    while time.monotonic() < deadline:
        if responds(url):
            return
        if process.poll() is not None:
            break
        time.sleep(2)
    tail = "\n".join((LOGS / f"{name}.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
    raise RuntimeError(f"{name} did not become ready. Last log lines:\n{tail}")


def start_qdrant(state):
    if responds("http://127.0.0.1:6333/readyz"):
        return
    folder = LIVE / "qdrant"
    binary = folder / "qdrant"
    if not binary.exists():
        say("Downloading Qdrant 1.16.2")
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / "qdrant.tar.gz"
        with urlopen(QDRANT_URL, timeout=120) as response:
            archive.write_bytes(response.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != QDRANT_SHA256:
            raise RuntimeError("Qdrant download does not match its release checksum")
        with tarfile.open(archive) as bundle:
            bundle.extract("qdrant", folder, filter="data")
    env = {**os.environ, "QDRANT__SERVICE__HOST": "127.0.0.1", "QDRANT__TELEMETRY_DISABLED": "true"}
    process = spawn("qdrant", [str(binary)], state, env, folder)
    wait_ready("qdrant", process, "http://127.0.0.1:6333/readyz", minutes=2)
    say("Qdrant is ready")


def start_model(key, plan, state):
    health = f"http://127.0.0.1:{PORTS[key]}/health"
    if responds(health):
        return
    gpu, fraction = plan[key]
    before = float(gpu_rows()[int(gpu)]["memory.used"])
    say(f"Starting {key} on GPU {gpu} (memory fraction {fraction})")
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.pop("VLLM_API_KEY", None)
    # Kaggle mounts the NVIDIA driver outside the default linker path.
    if Path("/usr/local/nvidia/lib64").is_dir():
        env["LIBRARY_PATH"] = os.pathsep.join(filter(None, ["/usr/local/nvidia/lib64", env.get("LIBRARY_PATH")]))
    command = [sys.executable, "server.py", "--model", key, "--gpu", gpu, "--memory", str(fraction)]
    process = spawn(key, command, state, env)
    wait_ready(key, process, health)
    state["services"][key] = {
        "gpu": gpu, "memory_fraction": fraction,
        "gpu_memory_added_mib": float(gpu_rows()[int(gpu)]["memory.used"]) - before,
        "command": json.loads(subprocess.check_output([*command, "--dry-run"], cwd=ROOT, text=True))["command"],
    }
    say(f"{key} is ready")


def up(args):
    if platform.system() != "Linux":
        raise SystemExit("vLLM needs Linux. Open notebook/live_run.ipynb on Kaggle with GPU T4 x2.")
    gpus = gpu_rows()
    plan = gpu_plan(gpus)
    say("GPUs: " + ", ".join(f"{g['name']} {g['memory.total']} MiB" for g in gpus))
    LIVE.mkdir(parents=True, exist_ok=True)
    state = read_json(STATE) if STATE.exists() else {"pids": {}, "services": {}}
    state["gpus"] = gpus
    failures = []

    def start_rerankers():
        try:
            # One at a time: vLLM profiles free memory while it starts.
            for key in ("bge", "qwen"):
                start_model(key, plan, state)
        except Exception as error:
            failures.append(error)

    try:
        run("scripts/prepare_dataset.py")
        start_qdrant(state)
        start_model("embedding", plan, state)
        endpoints = [part for key, port in PORTS.items() for part in ("--endpoint", f"{key}=http://127.0.0.1:{port}")]
        run("-m", "src.workflow", "configure", *endpoints)
        rerankers = threading.Thread(target=start_rerankers)
        rerankers.start()
        if len(gpus) == 1:
            rerankers.join()
        say("Building the index while the rerankers start (12,582 chunks, about 30 minutes on one T4)")
        run("-m", "src.workflow", "setup", "--variants", "E0")
        rerankers.join()
        if failures:
            raise failures[0]
        run("-m", "src.workflow", "preflight", "--variants", *VARIANTS)
    finally:
        write_json(STATE, state)
    say("All services are ready")


def open_study():
    from src.bootstrap import retrieval_pipeline
    from src.config import load_settings
    from src.data.sqlite_store import SQLiteStore
    from src.models.vllm_client import ModelClients
    from src.pipelines.index_pipeline import load_index_manifest
    from src.retrieval.qdrant_index import QdrantIndex
    settings = load_settings(CONFIG)
    clients = ModelClients(settings, list(PORTS))
    store = SQLiteStore(settings.metadata_path)
    manifest = load_index_manifest(settings, settings.chunks("main")[0], clients)
    index = QdrantIndex(settings, manifest["collection"], clients.dimension)
    pipelines = {v: retrieval_pipeline(settings, clients, index, store, settings.variants[v]) for v in VARIANTS}
    return settings, clients, store, index, pipelines


def demo(args):
    from src.core.entities import Query
    from src.experiments.checkpoint import select_queries
    settings, clients, store, index, pipelines = open_study()
    log = []
    try:
        gold = store.gold()
        if args.query:
            questions = [Query("typed-question", args.query, "demo")]
        else:
            # The first test questions in the study's own fixed order, not picked by result.
            questions = select_queries(store.queries("test"), args.questions, settings.seed)
        warm = store.queries("dev")[0]
        for pipeline in pipelines.values():
            pipeline.retrieve(warm)
        clients.drain()
        for number, query in enumerate(questions, start=1):
            relevant = gold.get(query.query_id, set())
            print(f"\n=== Question {number}/{len(questions)}: {query.text}")
            for variant, pipeline in pipelines.items():
                result = pipeline.retrieve(query)
                clients.drain()
                texts = {c.doc_id: c.best_chunk.text for c in result.candidates}
                rank = next((i for i, d in enumerate(result.ranked_doc_ids, 1) if d in relevant), None)
                found = "" if not relevant else f" | first correct document: {'rank ' + str(rank) if rank else 'not in top 10'}"
                print(f"\n{LABELS[variant]} | {result.timing.total_ms:.0f} ms{found}")
                for position, doc_id in enumerate(result.ranked_doc_ids[:args.top], start=1):
                    mark = "*" if doc_id in relevant else " "
                    print(f"  {mark} {position}. {' '.join(texts[doc_id].split())[:110]}", flush=True)
                log.append({"query_id": query.query_id, "query": query.text, "variant": variant,
                            "ranking": result.ranked_doc_ids, "first_correct_rank": rank,
                            "total_ms": result.timing.total_ms})
    finally:
        index.close()
        store.connection.close()
        clients.close()
    print("\n* = correct document in the dataset labels")
    for variant in VARIANTS:
        rows = [row for row in log if row["variant"] == variant]
        top5 = sum(1 for row in rows if row["first_correct_rank"] and row["first_correct_rank"] <= 5)
        hits = "" if args.query else f" | correct document in top 5: {top5}/{len(rows)}"
        print(f"{LABELS[variant]:<15} | mean {sum(r['total_ms'] for r in rows) / len(rows):.0f} ms{hits}")
    path = LIVE / "demo.json"
    write_json(path, {"note": "Demonstration only; the reported numbers come from `measure`.", "rows": log})
    print(f"Demo log: {path}")


def summarize_usage(path):
    peaks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != 5:
            continue
        try:
            memory, load = float(cells[2]), float(cells[3])
        except ValueError:
            continue
        row = peaks.setdefault(cells[1], {"peak_memory_mib": 0.0, "peak_utilization_percent": 0.0, "samples": 0})
        row["peak_memory_mib"] = max(row["peak_memory_mib"], memory)
        row["peak_utilization_percent"] = max(row["peak_utilization_percent"], load)
        row["samples"] += 1
    return peaks


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def measure(args):
    state = read_json(STATE)
    pointer = LIVE / "session.json"
    folder = LIVE / "hardware"
    if not args.resume:
        shutil.rmtree(folder, ignore_errors=True)
        pointer.unlink(missing_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    smi = lambda: subprocess.check_output(["nvidia-smi"], text=True)
    segment = len(list(folder.glob("gpu-usage-*.csv")))
    (folder / f"nvidia-smi-start-{segment}.txt").write_text(smi(), encoding="utf-8")
    usage = folder / f"gpu-usage-{segment}.csv"
    names = ", ".join(gpu["name"] for gpu in gpu_rows())
    command = ["-m", "src.workflow", "measure", "--variants", *VARIANTS, "--samples", args.samples,
               "--session-file", pointer, "--host-note", f"single host: {names}; services on loopback"]
    if args.resume:
        command += ["--resume", read_json(pointer)["session"]]
    with usage.open("w", encoding="utf-8") as stream:
        sampler = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw",
             "--format=csv,noheader,nounits", "-l", "1"], stdout=stream, stderr=subprocess.DEVNULL)
        try:
            run(*command)
        finally:
            sampler.terminate()
            sampler.wait()
    (folder / f"nvidia-smi-end-{segment}.txt").write_text(smi(), encoding="utf-8")
    for log in LOGS.glob("*.txt"):
        shutil.copy(log, folder / f"service-{log.name}")
    session = Path(read_json(pointer)["session"])
    target = session / "hardware"
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(folder, target)
    peaks = {}
    for path in sorted(target.glob("gpu-usage-*.csv")):
        for gpu, row in summarize_usage(path).items():
            kept = peaks.setdefault(gpu, dict(row, samples=0))
            kept["samples"] += row["samples"]
            for key in ("peak_memory_mib", "peak_utilization_percent"):
                kept[key] = max(kept[key], row[key])
    write_json(session / "hardware.json", {
        "captured_with": "nvidia-smi on the measurement host, sampled every second during the five runs",
        "gpus": state["gpus"], "usage_during_measurement": peaks, "services": state["services"],
        "memory_note": "vLLM reserves memory up to its fraction, so this is memory held, not the minimum needed.",
        "host": {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(),
                 "vllm": importlib.metadata.version("vllm"), "git_commit": commit()},
        "files_sha256": {path.name: file_hash(path) for path in sorted(target.iterdir())},
    })
    from src.study import print_session, verify_session
    print_session("live", verify_session(session))
    archive = Path(args.output or ROOT / "artifacts" / "live") / f"session-{session.name}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        # Checkpoints repeat the run logs and are only needed to resume, so they stay behind.
        for path in sorted(p for p in session.rglob("*") if p.is_file() and "checkpoints" not in p.parts):
            bundle.write(path, path.relative_to(session.parent).as_posix())
    say(f"Session saved: {archive} ({archive.stat().st_size / 1e6:.0f} MB)")


def publish(args):
    from src.study import print_session, verify_session
    with zipfile.ZipFile(args.file) as bundle:
        names = [name for name in bundle.namelist() if not name.endswith("/")]
        sessions = {name.split("/")[0] for name in names}
        if len(sessions) != 1 or any(".." in Path(name).parts or Path(name).is_absolute() or "\\" in name for name in names):
            raise SystemExit("This is not a session archive made by `live.py measure`")
        session = SESSIONS / sessions.pop()
        if session.exists():
            raise SystemExit(f"{session} already exists")
        bundle.extractall(SESSIONS)
    try:
        verified = verify_session(session)
    except Exception:
        shutil.rmtree(session)
        raise
    write_json(POINTER, {"session": session.name})
    print_session("live", verified)
    say(f"Published {session.name}. `python reproduce.py` now verifies it too. Update REPORT.md, the slides and TALK.md.")


def down(args):
    if not STATE.exists():
        return
    state = read_json(STATE)
    for name, pid in state["pids"].items():
        try:
            os.killpg(pid, signal.SIGTERM)
            say(f"Stopped {name}")
        except ProcessLookupError:
            pass
    STATE.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("up").set_defaults(action=up)
    show = commands.add_parser("demo")
    show.add_argument("--questions", type=int, default=3)
    show.add_argument("--query", help="Ask your own question instead of test questions")
    show.add_argument("--top", type=int, default=5)
    show.set_defaults(action=demo)
    full = commands.add_parser("measure")
    full.add_argument("--samples", type=int, default=200)
    full.add_argument("--resume", action="store_true", help="Continue the last interrupted session")
    full.add_argument("--output", help="Folder for the session ZIP")
    full.set_defaults(action=measure)
    commands.add_parser("down").set_defaults(action=down)
    add = commands.add_parser("publish")
    add.add_argument("file", type=Path)
    add.set_defaults(action=publish)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
