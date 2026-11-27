# RAG retrieval and evaluation pipeline

A retrieval-first RAG pipeline on Azure AI Search. The focus is on the parts that usually get skipped: repeatable ingestion, measuring retrieval quality, and refusing answers that are not backed by a retrieved chunk.

Personal project, built on my own Azure subscription. The test corpus is public ML papers.

## What it does

```
data/pdf/raw ──► feed ──► landing ──► ingest ──► staging (pages) ──► curated (chunks)
                 sha256 dedupe         extract, clean, chunk 350 tokens / 50 overlap
                                                                       │
                                            embed_and_upsert ◄─────────┘
                                                   │
                                     Azure AI Search (vector index)
                                                   │
             ┌─────────────────────────────────────┴───────────────────┐
             ▼                                                         ▼
   POST /ask  (app/main.py)                         scripts/eval_retrieval.py
   retrieve top k, answer with GPT,                 Hit@k, Recall@k, MRR@k on a
   check every citation                             labelled set, log to MLflow,
                                                    fail if below thresholds
```

### The parts worth looking at

**Citation check (`core/generate.py`).** The model must answer in short lines, each ending with one citation like `[file.pdf|4]`. After generation, every line is checked: exactly one citation, and the citation must be one of the chunks that was actually retrieved. If any line fails, the whole answer is replaced with a refusal. This stops the model from inventing sources, which prompt rules alone don't.

**Retrieval eval with gates (`scripts/eval_retrieval.py`, `check_eval_thresholds.py`).** For each labelled question it runs the real retrieval, compares returned `file|page` keys against the expected ones, and reports Hit@k, Recall@k and MRR@k. The gate script fails the run if Hit or Recall is below 0.85 or MRR below 0.60 (set with `MIN_HIT`, `MIN_RECALL`, `MIN_MRR`). The idea is that a change to chunking or embeddings can't be merged if it makes retrieval worse.

**Ingestion that can be re-run (`pipelines/`).** New PDFs are hashed so the same file is never fed twice. Each PDF goes landing, staging, curated, with per-file limits (size, timeout, chunks per page) and scanned-PDF detection, so one bad file doesn't stop the batch.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install ".[dev,tracking]"
cp .env.example .env        # fill in Azure Search and Azure OpenAI values

# put PDFs in data/pdf/raw, then
python -m pipelines.feed
python -m pipelines.ingest
python -m scripts.embed_and_upsert

uvicorn app.main:app --reload
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"query": "What is multi-head attention?", "k": 5}'
```

Evaluate retrieval:

```bash
python -m scripts.eval_retrieval          # writes data/eval/report.json
python scripts/check_eval_thresholds.py   # exits non-zero if below thresholds
```

Or with Docker (API plus a local MLflow server):

```bash
docker compose -f infra/docker/docker-compose.yml up --build
```

## Tests and CI

```bash
ruff check .
pytest -q
```

Unit tests cover the citation check (valid, made-up and missing citations) and the eval metrics. They need no Azure keys. GitHub Actions runs lint and tests on every push.

The retrieval eval needs a live index, so its workflow (`retrieval-eval`) runs on demand from the Actions tab, using repo secrets.

## Limitations

- **The eval set is tiny.** `data/eval/queries.jsonl` has 5 questions about one paper. It proves the harness works end to end, not that retrieval is good. A real set needs 100 or more questions written by people who know the documents.
- Retrieval is vector only, no keyword search or reranking.
- No graph yet. The repo name comes from the original plan to add a LangGraph agent on top, which I haven't built here (the agent work is in my `iosa-rag` repo).
- Scanned PDFs are detected and skipped, not OCR'd.
- No auth on the API.
