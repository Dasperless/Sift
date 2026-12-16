# Sift

**Sift** is a lightweight, confidence-gated message router and human-in-the-loop triage service powered by [Kev](https://github.com/Dasperless/Kev) (`/v1/systemone`).

Incoming messages are queued in SQLite, scored asynchronously against Kev for category probabilities and urgency, gated by configurable confidence and margin thresholds, and either dispatched to downstream actions or routed into a review queue that exports fine-tuning JSONL.

## Features

- **Async Ingestion & Background Worker** — Non-blocking `POST /api/ingest` backed by SQLite (WAL mode) and a concurrent worker loop.
- **Confidence & Margin Gating** — Per-category or global `min_confidence` plus `min_margin` checks prevent ambiguous classifications from firing webhooks.
- **Urgency Detection** — Optional Kev `noul` urgency scoring with configurable threshold.
- **Sift Studio UI** — Built-in dark-mode web UI at `/` for editing `routing.yaml`, running live or offline-mock routing simulations, and labeling items in the review queue.
- **Fine-Tuning Export** — One-click `GET /api/reviews/export.jsonl` stream of human-labeled review items.

## Setup

Sift uses [uv](https://docs.astral.sh/uv/) for dependency management:

```bash
uv sync
```

## Running Sift

Start the API server, background worker, and Sift Studio UI:

```bash
uv run uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser to access **Sift Studio**.

## Running Tests

```bash
uv run pytest
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Sift Studio web UI |
| `POST` | `/api/ingest` | Enqueue `{"text": "..."}` for async routing (`202 Accepted`) |
| `GET` | `/api/jobs/{job_id}` | Fetch current job status, probabilities, and gate decision |
| `POST` | `/api/simulate` | Dry-run `{"text": "...", "mock": false}` without writing to the DB |
| `GET` | `/api/config` | Read active `RoutingConfig` |
| `PUT` | `/api/config` | Validate and atomically persist updated `RoutingConfig` to `routing.yaml` |
| `GET` | `/api/reviews` | List `needs_review` jobs (`?limit=100&offset=0`) |
| `POST` | `/api/reviews/{job_id}/label` | Submit `{"label": "<category_key>"}` to mark a job reviewed |
| `GET` | `/api/reviews/export.jsonl` | Stream human-labeled reviews as NDJSON (`sift-reviews.jsonl`) |

## Connecting to Kev

You can configure the Kev backend either by editing `routing.yaml` directly or via the **Config Editor** tab in Sift Studio (changes are persisted atomically to `routing.yaml` and take effect immediately).

### Local `kev-0.8b` Server

Point `kev.base_url` at your local Kev server (default `http://localhost:8080`):

```yaml
kev:
  base_url: "http://localhost:8080"
  api_key: null
  timeout_seconds: 30.0
```

### Hosted Modal `kev-4b` Server

Point `kev.base_url` at your Modal deployment URL and set `api_key` if your endpoint requires bearer authentication:

```yaml
kev:
  base_url: "https://<your-workspace>--kev-4b-serve.modal.run"
  api_key: "<your-api-key>"
  timeout_seconds: 60.0
```

> **Tip:** To explore gating thresholds and the UI without a running Kev server, switch the **Test & Simulator** tab in Sift Studio to **Offline Mock** mode (or pass `"mock": true` to `POST /api/simulate`).