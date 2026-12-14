# Financial News Retrieval

## Introduction

Research question: Does adding BGE or Qwen reranking to dense financial-news retrieval improve document-level Recall@5 and MRR@10, and how many milliseconds does it add to p95 retrieval latency?

This research repository compares **BGE** and **Qwen** reranking with their own contemporaneous dense baselines. Both completed comparisons use the same 200 test questions, five runs, frozen model revisions and fixed retrieval settings. The study addresses seminar topic C4: chunking and reranking for RAG.

## Reproduce the recorded study

From the repository root with Python 3.12+, run `python reproduce.py`. No packages, API key, dataset, Docker or GPU are needed. It verifies both five-run sessions, recomputes quality, prints median/IQR and writes `results/verification/study.json`. Latency is summarized from recorded timings, not measured again. For a new live measurement follow the complete setup below and run `python measure.py --treatment bge` or `python measure.py --treatment qwen`.

## Pipeline

![Offline indexing and online retrieval methods](docs/pipeline.svg)

Offline, split news into 1,024-token windows with 200-token overlap, embed them with Qwen3-Embedding-0.6B and store the normalized 1,024-dimensional vectors in Qdrant. SQLite retains document and chunk text.

Online, embed the instructed query and retrieve the top 300 chunks by exact cosine search. MaxP aggregation keeps each document's highest-scoring chunk and selects 30 documents. E0 orders them by dense score; E1 reranks those same representatives with BGE; E2 reranks them with Qwen. Each method returns ten documents. Candidate fingerprints must agree within each E0/treatment pair; rerankers do not retrieve new candidates.

```mermaid
flowchart LR
    N[News documents] --> W[1024-token windows / overlap 200]
    W --> DE[Qwen3 document embedding]
    DE --> V[(Qdrant vectors)]
    W --> M[(SQLite chunk text)]
    Q[Query] --> QE[Qwen3 query embedding]
    QE --> S[Exact cosine / 300 chunks]
    V --> S
    S --> P[MaxP / 30 documents]
    M --> P
    P --> E0[E0: dense order]
    P --> E1[E1: BGE reranking]
    P --> E2[E2: Qwen reranking]
    E0 --> O[Top 10 documents / evaluate]
    E1 --> O
    E2 --> O
```

## Dataset

We use the news corpus and news-only questions from [FinTMMBench](https://github.com/lijunfeng99/FinTMMBench)

| Item                                                       | Recorded count |
| ---------------------------------------------------------- | -------------: |
| News documents                                             |          3,143 |
| Original questions across modalities                       |          5,676 |
| Eligible news-only questions with resolved references      |          1,574 |
| Development / test questions                               |    314 / 1,260 |
| Relevant question-document pairs across eligible questions |          2,162 |
| **Questions evaluated per comparison**                     |        **200** |
| Indexed chunks                                             |         12,582 |

Preparation validates IDs/references, normalizes whitespace, and groups duplicate question text before splitting with seed 42. Sorting hashes of seed and query ID selects 200 test questions, reused across both comparisons and all five runs. Counts, exclusions, input hashes and split IDs are preserved in each session. These are not 1,000 independent questions.

`python scripts/prepare_dataset.py` fetches the pinned snapshot and verifies input hashes, without relying on the checkout's legacy dataset gitlink. Consult upstream data/model terms before redistribution or use beyond this study.

## Experiments

### Protocol

| Variant | Retrieval                                                          |
| ------- | ------------------------------------------------------------------ |
| E0      | Qwen3 embedding, exact cosine search and MaxP document aggregation |
| E1      | Same candidates reranked with `BAAI/bge-reranker-v2-m3`            |
| E2      | Same candidates reranked with `Qwen/Qwen3-Reranker-0.6B`           |

`Qwen/Qwen3-Embedding-0.6B` produces normalized 1,024-dimensional vectors for 1,024-token windows with 200 overlap. Dense retrieval returns 300 chunks, reduced to 30 documents using each document's best chunk. Rerankers score those representatives and return ten documents. Candidate fingerprints must match within each E0/treatment pair.

Five runs use seeds 42–46, shuffled question order and rotating variant order. Each run warms up on 20 development questions per variant.

Python/SQLite and Docker Qdrant run locally. Latency includes embedding, search, aggregation, metadata fetch and reranking, including TCP/TLS and network delay; it excludes indexing and warmup. This is deployment latency, not GPU-only inference time.

### Results

Cells show **median [IQR] across five runs**. Recall is a fraction, MRR dimensionless, latency milliseconds. IQR = q3 − q1; percentiles use linear interpolation. Paired p95 deltas are computed per run before aggregation.

| Session / variant |            Recall@5 |              MRR@10 |             p95 ms |  Paired delta p95 ms |
| ----------------- | ------------------: | ------------------: | -----------------: | -------------------: |
| BGE / E0          |        0.326667 [0] |        0.238633 [0] |  967.820 [167.263] |            reference |
| BGE / E1          | 0.373750 [0.002500] |        0.288558 [0] | 11232.926 [76.330] | +10291.971 [160.897] |
| Qwen / E0         |        0.326667 [0] |        0.238633 [0] | 1203.477 [242.659] |            reference |
| Qwen / E2         |        0.449583 [0] | 0.356278 [0.002423] | 4507.767 [256.229] |   +3366.779 [59.439] |

Raw evidence: [BGE session](results/financial-news-reranking-v1/20261213T095659Z-51a76390), [Qwen session](results/financial-news-reranking-v1/20261213T154704Z-9a4fce92). Both contain five complete runs, raw requests/responses, rankings, package records and hashes. Earlier failed attempts are excluded from findings.

BGE improved Recall@5 by 4.708 percentage points; Qwen improved it by 12.292 points versus its baseline. BGE resumed across three hosting segments; Qwen completed in one. These are two paired deployment comparisons, not a causal claim that one model is intrinsically faster. A zero quality IQR on repeated fixed questions does not imply zero generalization uncertainty.

## Requirements and installation

Offline replay needs only Python 3.12+ and this repository. Live measurement needs Python 3.12, Git, Docker for local Qdrant, and a compatible Linux x86_64 CUDA GPU host. The host can be local or remote; no particular cloud provider is required. Other CUDA GPU models may be used, but their timings are new measurements. This release does not promise compatibility with every GPU architecture.

All install dependencies are in `requirements.txt`. Windows skips the Linux-only vLLM entry. On Linux this unified installation also installs the model runtime; the recorded client package snapshots in the two sessions remain historical evidence, not extra install manifests.

```powershell
git clone https://github.com/zintomvn/financial-rag.git
cd financial-rag
# Windows: start Docker Desktop, then:
.\scripts\setup.ps1
.\financial-rag-venv\Scripts\Activate.ps1
```

On Linux use Python 3.12:

```bash
python3.12 -m venv financial-rag-venv
source financial-rag-venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_dataset.py
cp -n .env.example .env
docker compose up -d --build --wait qdrant
```

## GPU model server

On the GPU machine, clone this same repository, create a Python 3.12 environment and install `requirements.txt`. Put a private `VLLM_API_KEY` in `.env` on both host and client. Do not commit it. The model revisions are already frozen in `configs/models.lock.json`; do not regenerate the lock for a reproduction.

Start each process in its own terminal. Default binding is loopback:

```bash
python server.py --model embedding --gpu 0
python server.py --model bge --gpu 1
# For the Qwen comparison, stop BGE and replace it with:
python server.py --model qwen --gpu 1
```

These examples use two GPUs, one per service. On a single sufficiently large GPU use `--gpu 0` for both services; select `--memory` fractions whose sum leaves headroom. Memory use depends on hardware and model context; this configuration must be validated on your host and cannot be assumed to reproduce the historical latency. `--port`, `--memory`, `--tensor-parallel-size` and `--host` are configurable. Preview the frozen command without a GPU using `python server.py --model bge --dry-run`.

For a remote server, forward the native ports from the client, keeping the SSH connection open:

```bash
ssh -N -L 8000:127.0.0.1:8000 -L 8001:127.0.0.1:8001 -L 8002:127.0.0.1:8002 user@gpu-host
```

An existing authenticated HTTPS reverse proxy is also supported. Public binding requires an API key; terminate TLS at your reverse proxy. No notebook or tunnel service is required by the workflow.

## Configure, index and measure

From the client repository root, after servers and Qdrant are ready:

```powershell
python -m src.workflow configure --endpoint embedding=http://127.0.0.1:8000 --endpoint bge=http://127.0.0.1:8001
python -m src.workflow preflight --variants E0 E1
python -m src.workflow setup --variants E0 E1
python -m src.workflow check
python measure.py --treatment bge
```

`setup` prepares SQLite and builds/verifies the dense index. `measure.py` performs five paired runs on the fixed 200 test questions, prints metrics and writes a new session under `results/financial-news-reranking-v1/`.

For Qwen, start its server and run this complete sequence (also valid as the first comparison on a fresh clone):

```powershell
python -m src.workflow configure --endpoint embedding=http://127.0.0.1:8000 --endpoint qwen=http://127.0.0.1:8002
python -m src.workflow preflight --variants E0 E2
python -m src.workflow setup --variants E0 E2
python -m src.workflow check
python measure.py --treatment qwen
```

Replace loopback origins with your HTTPS origins when using a reverse proxy. Unchanged embedding/index identity permits index reuse. Use `python measure.py --treatment bge --split dev` for design exploration, then freeze the design before the test run. Different hardware, transport or runtime settings require a new session and its own baseline; historical IQR is not a promise about new Internet timings.

For pause/resume use `scripts/evaluate.ps1 -Action start|stop|resume|status|logs -Treatment bge|qwen`. Checkpoints commit complete query pairs; resume repeats an unfinished pair and warms up again. Changed source/config is rejected. Historical sessions have had unused metadata removed for submission and are replay-only; do not resume them.

## Presentation and verification

`slides.html` is an eight-slide scientific presentation in English: Introduction, Research question, Pipeline, Datasets, Results, Analysis, Conclusion, Thanks. It uses a white background, black text and embedded Shantell Sans, the tldraw draw-style font. No page notes are shown. Arrow keys navigate; E toggles text editing. `TALK.md` contains the matching Vietnamese three-member speaking script. The final recording URL must still be supplied by the team.

`python scripts/build_slides.py` rebuilds the HTML and pipeline diagram from verified results and the exact research question in REPORT.md. The first build downloads the font and its OFL license into `assets/fonts/` and creates static font instances for reliable PDF rendering; later builds and the finished HTML work offline. Font reference: [tldraw fonts](https://tldraw.dev/installation#fonts).

```powershell
python reproduce.py
python -m unittest discover -s test -p 'test_*.py'
python scripts/render_report.py
python -m playwright install chromium
python scripts/export_slides.py
```

To use installed Chrome instead of downloading Chromium: `python scripts/export_slides.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"`. HTML and exported PDF share the same layout. Browser binaries are separate from pip packages.

## Evidence and sources

The release contains the two complete reported sessions. Failed/unreported attempts and obsolete implementation snapshots were archived outside the submission tree. See `results/evidence/README.md` for metadata cleanup and verification boundaries. A public clean-clone live GPU run has not been performed by this cleanup.

Official sources accessed 2026-12-14: [FinTMMBench](https://github.com/lijunfeng99/FinTMMBench), [Qwen embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), [BGE](https://huggingface.co/BAAI/bge-reranker-v2-m3), [Qwen reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B), [vLLM GPU installation](https://docs.vllm.ai/en/v0.14.0/getting_started/installation/gpu/), [vLLM pooling](https://docs.vllm.ai/en/v0.14.0/models/pooling_models/), [vLLM reproducibility](https://docs.vllm.ai/en/v0.14.0/usage/reproducibility/), [Qdrant query API](https://api.qdrant.tech/v-1-16-x/api-reference/search/query-points). Visual reference: [tldraw](https://www.tldraw.com/); the slides use original HTML/SVG rather than the application or its assets.
