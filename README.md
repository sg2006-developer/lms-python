# Learnova: RAG-Based Learning Management System

An AI-powered LMS. Learners ask questions in plain English and get pointed to the **exact course video and timestamp** (RAG over Whisper transcripts). While they watch, a webcam model checks whether they are **paying attention**.

![Python](https://img.shields.io/badge/python-3.12-blue)
![Flask](https://img.shields.io/badge/flask-3.1-black)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20bge--m3%20%2B%20llama3.2-purple)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)

![Course assistant](docs/screenshots/course-assistant.png)

> Team project, forked from [Sandy-383/lms-python](https://github.com/Sandy-383/lms-python).
> The RAG video search also runs as its own service: **[sg2006-developer/RAG](https://github.com/sg2006-developer/RAG)**.

| Dashboard | Study planner | Login |
|---|---|---|
| ![](docs/screenshots/dashboard.png) | ![](docs/screenshots/schedule.png) | ![](docs/screenshots/login.png) |

---

## Features

- **Course assistant (RAG).** Ask "where is padding explained?" and get an answer plus clickable sources (video number, title, timestamp, similarity score). It searches 7,252 transcript chunks from 18 videos, embedded with `bge-m3` (1024-dim), and `llama3.2` writes the answer.
- **Attention tracking.** The browser sends a webcam frame every 2 s. The server checks that a face is present and the eyes are open (Eye Aspect Ratio on MediaPipe landmarks, or OpenCV Haar cascades as a fallback).
- **Engagement model (optional).** A C3D 3D-CNN trained on DAiSEE scores boredom, engagement, confusion and frustration over 16-frame clips. It is off by default because it needs PyTorch and a 111 MB checkpoint.
- **LMS core.** Session auth, a dashboard (progress, weekly hours, login heatmap), courses with module completion, todos, and a study planner (tasks with priority, snooze and stats).
- **Production basics.** App factory with blueprints, env-driven config with a strict production mode, input validation, rate limits, security headers, `/healthz` and `/readyz`, Postgres, Docker, Caddy HTTPS, and CI.
- **Degrades instead of crashing.** If Ollama is down, the generation step returns the matching timestamps without an LLM answer. If the embeddings or C3D weights are missing, `/readyz` says why. If the focus feature is off, the UI stops the camera.

## Tech stack

| Layer | Tools |
|---|---|
| Backend | Python 3.12, Flask 3, Flask-SQLAlchemy, gunicorn |
| Data | PostgreSQL 16 (SQLite for local dev and tests) |
| RAG | Ollama (`bge-m3` embeddings, `llama3.2` generation), NumPy cosine search, joblib/pandas index |
| Ingestion (in the RAG repo) | ffmpeg, OpenAI Whisper |
| Vision | OpenCV, MediaPipe Tasks FaceLandmarker, PyTorch C3D |
| Frontend | Vanilla JS SPA, CSS, YouTube IFrame API |
| Ops | Docker (multi-stage), Compose profiles, Caddy, GitHub Actions, ruff, pytest |

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI[SPA: public/app.js]
        CB[Chat widget]
        CAM[Webcam, 1 frame / 2 s]
    end
    subgraph Flask app [Flask app: lms/]
        AUTH[auth / learning / schedule blueprints]
        AI[ai blueprint: /chat, /api/focus/*]
        RAG[RAGService]
        FOC[FocusService]
    end
    DB[(PostgreSQL)]
    IDX[(embeddings.joblib<br/>7,252 x 1024)]
    OLL[Ollama<br/>bge-m3 + llama3.2]
    EXT[Standalone RAG service<br/>optional]
    C3D[C3D model<br/>optional]

    UI --> AUTH --> DB
    CB --> AI --> RAG
    CAM --> AI --> FOC
    RAG -- local mode --> IDX
    RAG -- local mode --> OLL
    RAG -- RAG_SERVICE_URL set --> EXT
    FOC --> C3D
```

### Course assistant request flow

```mermaid
sequenceDiagram
    participant U as Learner
    participant F as Flask /chat
    participant O as Ollama
    participant I as Vector index
    U->>F: POST /chat {"message": "where is padding taught?"}
    F->>F: login check, rate limit, validate (<=500 chars)
    F->>O: /api/embed (bge-m3)
    O-->>F: 1024-dim query vector
    F->>I: dot product with L2-normalised matrix, top-k (argpartition)
    I-->>F: 6 chunks (video, title, start, end, text, score)
    F->>O: /api/generate (llama3.2, grounded prompt)
    alt LLM answers
        O-->>F: "Watch video 18 at 5:42 ..."
    else timeout or error
        F->>F: fallback: list the matched timestamps
    end
    F-->>U: {answer, sources[], degraded}
```

### Attention tracking flow

```mermaid
flowchart TD
    A[JPEG frame, base64] --> B{decode OK?}
    B -- no --> E400[400 Invalid image]
    B -- yes --> C[per-user detector<br/>own lock, 10 min TTL]
    C --> D{face found?}
    D -- no --> N1[focused=false<br/>'No face detected']
    D -- yes --> EAR{EAR >= 0.20<br/>or eyes found}
    EAR -- no --> N2[focused=false<br/>'Eyes closed']
    EAR -- yes --> Y[focused=true]
    C -. C3D_ENABLED .-> BUF[16-frame buffer of 112x112 face crops]
    BUF --> M[C3D forward, shared model] --> S[boredom / engagement /<br/>confusion / frustration]
```

## Getting started

### Prerequisites

- Python 3.12 and [uv](https://github.com/astral-sh/uv) (or plain `venv` and `pip`)
- Optional: Docker, [Ollama](https://ollama.com) with `bge-m3` and `llama3.2`, Git LFS for the large files

### Local setup

```bash
git clone https://github.com/sg2006-developer/lms-python && cd lms-python
git lfs pull                       # embeddings.joblib (67 MB), C3D checkpoint (111 MB), demo videos
make install                       # .venv with core + dev deps
cp .env.example .env               # defaults work for local dev
make run                           # http://127.0.0.1:5000
```

Log in with the demo account `student@example.com` / `password`. Demo accounts are only created when `SEED_DEMO_USERS=true`, which is the default outside production.

For the AI answers, run Ollama locally: `ollama pull bge-m3 && ollama pull llama3.2`.
For better focus tracking and the engagement model: `make install-ml`, then set `C3D_ENABLED=true`.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | `production` requires a real `SECRET_KEY`, turns on secure cookies and turns off demo users |
| `SECRET_KEY` | dev-only value | Signs the session cookie |
| `DATABASE_URL` | `sqlite:///local.db` | Postgres URL in production (`postgres://` is rewritten automatically) |
| `SESSION_COOKIE_SECURE` | `true` in prod | Set `false` for plain-HTTP local testing |
| `CORS_ORIGINS` | empty | Comma-separated origins allowed to call the API cross-origin |
| `SEED_DEMO_DATA` / `SEED_DEMO_USERS` | `true` / `true` outside prod | Seed courses and announcements / demo accounts |
| `RATE_LIMIT_LOGIN_PER_MIN` / `RATE_LIMIT_CHAT_PER_MIN` | `10` / `20` | Per-user (or per-IP) limits |
| `RAG_SERVICE_URL` | empty | If set, `/chat` is forwarded to the standalone RAG service |
| `EMBEDDINGS_FILE` | `embeddings.joblib` | Transcript index for local RAG mode |
| `OLLAMA_BASE_URL` | `http://localhost:11434/api` | Ollama API |
| `EMBED_MODEL` / `GEN_MODEL` | `bge-m3` / `llama3.2` | Ollama model names |
| `CHAT_TOP_K` | `6` | Chunks given to the LLM |
| `LLM_TIMEOUT` | `60` | Seconds to wait for generation |
| `VIDEO_URL_BASE` | empty | Prefix for clickable source links |
| `FOCUS_ENABLED` | `true` | Turn attention tracking on or off |
| `FOCUS_BACKEND` | `auto` | `auto`, `landmarker` (MediaPipe) or `haar` (OpenCV) |
| `FACE_LANDMARKER_MODEL` | `deep_learning/models/face_landmarker.task` | 3.7 MB MediaPipe model (`make landmarker`) |
| `C3D_ENABLED` | `false` | Load the C3D engagement model |
| `C3D_MODEL_PATH` | `deep_learning/checkpoints/best_model.pth` | 111 MB checkpoint |
| `FOCUS_SESSION_TTL` | `600` | Seconds before an idle user's detector state is freed |

### Run with Docker

```bash
docker compose up --build                          # Postgres + app on :5000
docker compose --profile llm up -d && make ollama-pull   # add Ollama
WITH_ML=1 docker compose up --build                # image with MediaPipe + CPU PyTorch
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile llm up   # NVIDIA host
```

The image doesn't include the large files. `embeddings.joblib`, the checkpoint and the videos are mounted at runtime, so a code change doesn't re-copy hundreds of MB. If a file is missing, only that feature turns off, and `/readyz` shows which one and why.

### Run tests

```bash
make test     # 54 tests; Ollama, the RAG service and the vision detectors are mocked
make lint     # ruff
```

### Continuous integration
The GitHub Actions workflow (ruff, pytest, Docker build + smoke test) is in `ci/github-actions.yml`. To turn it on, move it into place:
```bash
mkdir -p .github/workflows && git mv ci/github-actions.yml .github/workflows/ci.yml
```
It's kept outside `.github/workflows/` only because the token that pushed this branch couldn't write workflow files.

## Project structure

```
lms-python/
├── app.py                  # entry point (gunicorn app:app)
├── lms/
│   ├── __init__.py         # create_app(): config, DB, services, blueprints, error handlers
│   ├── config.py           # env-driven settings, strict production mode
│   ├── models.py           # SQLAlchemy models (users, courses, modules, tasks, ...)
│   ├── seed.py             # idempotent demo data
│   ├── auth.py             # session helpers, owner_required (prevents IDOR)
│   ├── ratelimit.py        # sliding-window limiter
│   ├── routes/             # auth, learning, schedule, ai (/chat, /api/focus/*), health
│   └── services/
│       ├── rag.py          # local index + Ollama, or proxy to the RAG service
│       └── focus.py        # per-user detectors, optional C3D
├── deep_learning/
│   ├── focus_detector.py   # FaceLandmarker EAR backend, Haar backend
│   ├── emotion_model.py    # C3D loading, 16-frame buffering, state labels
│   ├── c3d.py              # C3D network definition
│   └── checkpoints/        # best_model.pth (Git LFS)
├── training/               # original DAiSEE preprocessing / training scripts, Streamlit demo
├── public/                 # SPA (index.html, app.js, chatbot/)
├── tests/                  # pytest
├── Dockerfile, docker-compose*.yml, Caddyfile, Makefile
└── ci/github-actions.yml   # CI workflow (move to .github/workflows/)
```

## API reference

All JSON. Routes with `<user_id>` return 401 without a session and 403 if the session belongs to another user.

| Method | Path | Notes |
|---|---|---|
| POST | `/api/auth/signup` | `{name, email, password}`, password at least 8 characters, always creates a student |
| POST | `/api/auth/login` | `{email, password}`, sets the session cookie, rate-limited |
| POST | `/api/auth/logout` | Clears the session and the user's focus state |
| GET | `/api/auth/me` | Current user |
| POST | `/api/auth/forgot` | Simulated; same reply whether or not the email exists |
| GET | `/api/dashboard/<user_id>` | Progress, weekly hours, activity, todos, announcements |
| GET | `/api/courses`, `/api/courses/<id>` | Catalogue and detail with modules |
| POST | `/api/courses/<id>/complete` | `{userId, moduleId}`; the module must belong to the course |
| POST | `/api/todos/<user_id>` | `{todos: [str]}` (max 50) |
| GET/POST | `/api/schedule/<user_id>` | List (`?days=7`) / create a task |
| PUT/DELETE | `/api/schedule/<user_id>/<task_id>` | Update / delete |
| POST | `/api/schedule/<user_id>/<task_id>/complete`, `/snooze` | Mark done / push back `{minutes}` |
| GET | `/api/schedule/<user_id>/stats` | Pending, completed, total |
| POST | `/chat` | `{message}` returns `{answer, sources[], degraded}`; 503 if search is unavailable |
| POST | `/api/focus/analyze` | `{image: dataURL}` returns `{focused, reason, state, scores, buffer_fill, ...}` |
| GET | `/api/focus/status` | Backend in use, whether C3D is on, and why not |
| GET | `/healthz`, `/readyz` | Liveness; readiness (DB, RAG, focus) |

## How it works

**RAG, step by step.**
1. *Offline* (RAG repo): ffmpeg pulls the audio out of each video, Whisper turns it into timestamped segments, and each segment is embedded with `bge-m3` and stored as a row in a DataFrame (`embeddings.joblib`).
2. *At start-up* the app stacks all 7,252 vectors into one float32 matrix and divides each row by its length. Cosine similarity then becomes one matrix-vector product.
3. *Per question:* embed it, take the dot product, and pick the top 6 with `argpartition` (linear time, no full sort).
4. The 6 chunks go into a prompt that tells `llama3.2` to answer only from them and cite video and timestamp. The question is wrapped in `<question>` tags with any `<` and `>` removed, so it can't close the block and inject instructions.

**Focus detection.** The Eye Aspect Ratio is `(|p2-p6| + |p3-p5|) / (2·|p1-p4|)` over 6 eye landmarks. It drops toward 0 when the eye closes, and below 0.20 counts as closed. MediaPipe's old `mp.solutions` API is gone from current releases, so the code uses the Tasks `FaceLandmarker`, which has the same 478 landmarks and indices. Without MediaPipe it falls back to OpenCV Haar cascades: a face plus at least one detected eye counts as attentive.

**C3D engagement model.** A 3D CNN convolves over space and time, so it sees motion (yawns, looking away), not just one frame. Input is 16 face crops of 112×112. The output is 16 logits: 4 emotions × 4 intensity levels (DAiSEE labels). For each emotion, the score is P(high) + P(very high). It has 27.8 M parameters. One shared eval-mode model serves every user, and each user gets their own 16-frame buffer.

**Concurrency model.** gunicorn runs 1 worker with 8 threads. Per-user detector state and the shared C3D model live in process memory, and seeding runs once. MediaPipe and OpenCV objects aren't thread-safe, so each user has their own instance and their own lock.

## Measured numbers

Measured on a shared 8-core dev machine (CPU only), so treat them as rough.

| What | Result |
|---|---|
| Transcript index | 7,252 chunks, 18 videos, 1024-dim |
| Top-6 retrieval, original code (rebuild matrix + sklearn per request) vs pre-normalised matrix | 302 ms → 3.1 ms median (~98×; benchmark script in the RAG repo) |
| Focus check per 512×512 frame | Haar 45–67 ms, FaceLandmarker 14 ms |
| C3D forward pass, one 16-frame clip, CPU | ~390 ms |
| Tests | 54 passed, 86% line coverage (`lms` + `deep_learning`) |
| Core Docker image | ~735 MB (mostly OpenCV and pandas) |

The C3D model is reported to reach **~90% accuracy** on DAiSEE. That number comes from the original training run (`training/colab_training.py` prints per-emotion test accuracy). The run's log isn't in this repo, and the number hasn't been re-measured here.

## Deployment notes

- **Single VPS (EC2, Lightsail, Hetzner):** set `APP_ENV=production`, `SECRET_KEY`, `POSTGRES_*` and `DOMAIN` in `.env`, then run `docker compose --profile proxy --profile llm up -d`. Caddy gets a Let's Encrypt certificate automatically.
- **Render or Railway:** deploy the Dockerfile as a web service, attach managed Postgres (`DATABASE_URL`) and set `RAG_SERVICE_URL` to a separately deployed RAG service. Ollama needs a box with enough RAM (or a GPU), so these platforms usually point at an external one.
- **Fly.io:** `fly launch` picks up the Dockerfile. Mount a volume for the embeddings file.

## Limitations

- Rate limits and focus sessions live in memory, so scaling needs Redis and sticky sessions, not more gunicorn workers.
- The schema is created with `create_all()`. There are no Alembic migrations yet.
- The Haar fallback is a heuristic, and glasses or low light can confuse it.
- C3D scores on a single still image don't mean much. The model expects natural motion.
- Webcam frames are sent to the server. They're processed in memory and never stored, but on-device inference would be better for privacy.
- The `WITH_ML=1` Docker image wasn't built in this pass. The ML code path was checked in a local venv with the real checkpoint.

## Future work

- Run face detection in the browser (MediaPipe JS) and only send engagement scores
- Stream LLM tokens to the chat widget; hybrid BM25 + vector retrieval (already in the RAG service)
- Alembic migrations, Redis-backed rate limits, and OpenTelemetry traces
- A retrieval evaluation set (question → expected video/timestamp) to report recall@k
