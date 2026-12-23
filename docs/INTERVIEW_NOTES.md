# Interview notes: Learnova (RAG-based LMS)

## 30-second pitch

"Learnova is a learning management system with two AI features. The first is a course assistant. You ask something like 'where is padding explained?' and it uses retrieval-augmented generation over Whisper transcripts of the course videos to send you to the exact video and timestamp. I embedded about 7,000 transcript chunks with bge-m3 through Ollama, search them with cosine similarity, and have llama3.2 write a grounded answer. The second is attention tracking. The webcam checks whether the learner is present and has their eyes open, and an optional C3D video model trained on DAiSEE scores engagement, boredom, confusion and frustration. It's a Flask app on Postgres, Dockerised with CI, and if the models aren't available it keeps working instead of crashing."

## Architecture walkthrough (2 minutes)

1. **Frontend:** a vanilla-JS single-page app. The chat widget calls `POST /chat`. During a lesson the page grabs a webcam frame every 2 s and posts it to `/api/focus/analyze`.
2. **Flask app factory** (`lms/__init__.py`): it loads config from env, sets up SQLAlchemy, builds two services (`RAGService` and `FocusService`) and registers blueprints (auth, learning, schedule, ai, health). Services are injectable, which is how the tests swap in fakes for Ollama and the detectors.
3. **RAGService:** at start-up it loads the embeddings DataFrame and L2-normalises the matrix once. Per request it embeds the question with Ollama, takes a dot product, picks the top-k with `argpartition`, and generates with llama3.2. Setting `RAG_SERVICE_URL` makes it forward the request to the standalone RAG microservice instead.
4. **FocusService:** each user gets their own detector instance and lock, with a 10-minute idle TTL. The backend is chosen at start-up: MediaPipe FaceLandmarker with the Eye Aspect Ratio if available, otherwise OpenCV Haar cascades. C3D is added only if it's enabled, torch is installed and the checkpoint is real.
5. **Data:** Postgres stores users, courses, modules, completions, todos and tasks. The vector index is a file loaded into memory. At 7k × 1024 floats that's about 29 MB, so a vector database would be overkill.
6. **Ops:** gunicorn with 1 worker and 8 threads, Caddy for HTTPS, Docker Compose with profiles for Ollama, the proxy and GPU, GitHub Actions for lint, tests and a Docker smoke test.

## Key design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| In-memory NumPy index, not a vector DB | 7k vectors fit in about 29 MB, and one matrix-vector product is ~3 ms | Doesn't scale past roughly a million vectors. Swap in FAISS or pgvector then |
| Normalise the matrix once at start-up | Turns cosine into a dot product. The original rebuilt the matrix on every request (302 ms vs 3 ms) | Uses a little more memory at boot |
| `argpartition` for top-k | O(n) instead of an O(n log n) full sort | None worth mentioning |
| Fallback answer when generation fails | Users still get timestamps if Ollama is slow or down | The answer reads less naturally |
| 1 gunicorn worker, many threads | Per-user detector state, the shared C3D model and seeding all need one process | Scaling out needs Redis and sticky sessions |
| A detector per user, not a global one | MediaPipe and OpenCV objects aren't thread-safe. A shared buffer would mix different users' frames | More memory per active user, so idle sessions are evicted |
| One shared C3D model | Eval-mode forward passes don't change any weights, so one 111 MB copy serves everyone | A lock serialises forwards. That's cheap because it runs once per 16 frames |
| C3D is opt-in | Torch and the weights add over 1 GB to the image, and most deployments don't have a GPU | The default image only has face and eye presence |
| MediaPipe Tasks instead of `mp.solutions` | The legacy API was removed and the old wheel isn't on PyPI any more | Needs a 3.7 MB `.task` model download |
| Signup always creates a student | The original accepted `role` from the client, so anyone could register as admin | Admins have to be created another way |
| Session cookie + an owner check on every `<user_id>` route | Prevents IDOR: user 2 can't read `/api/dashboard/1` | The frontend still sends ids in URLs. `/me`-style routes would be cleaner |

## Likely questions

**Q: Why RAG and not fine-tuning?**
The course content changes, and I need citations (video plus timestamp). With RAG, adding a video only means embedding its transcript, and every answer can be traced to source chunks. Fine-tuning a model is expensive, it goes stale, and it can't point to a timestamp.

**Q: Why bge-m3?**
It's a strong open multilingual embedding model (1024-dim) that runs locally in Ollama. Multilingual support helps if transcripts or questions mix languages, and running locally means no API cost and no data leaves the machine.

**Q: How do you stop hallucinations?**
The prompt says to answer only from the excerpts and to say so when they don't cover the question. The sources are returned next to the answer, so the UI shows the evidence. A next step would be a minimum-similarity threshold and refusing when nothing scores above it.

**Q: How would you evaluate retrieval?**
Build a small labelled set of questions, each with the video and time window where it's answered. Then measure recall@k and MRR, and compare chunk sizes (one Whisper segment vs 30 s windows) and pure vector vs hybrid BM25 + vector. I haven't built that set yet, so I don't quote a retrieval accuracy.

**Q: What's the Eye Aspect Ratio?**
Take 6 landmarks around an eye. EAR = (sum of two vertical distances) / (2 × horizontal distance). An open eye scores about 0.25–0.35, and it drops toward 0 when the eye closes. The threshold is 0.20.

**Q: Why a 3D CNN for engagement?**
Engagement shows up over time: yawning, looking away, fidgeting. Conv3d kernels cover time as well as space, so the network learns motion directly from a 16-frame clip. A 2D CNN only sees one frame and would need an RNN on top.

**Q: You say ~90% accuracy. How was it measured?**
It's per-emotion accuracy on the DAiSEE test split, from the training script. I'd be careful with it: DAiSEE is heavily imbalanced (most clips are labelled highly engaged), so accuracy is inflated. Macro-F1 or per-class recall would be more honest, and that's on my list.

**Q: What happens when Ollama is down?**
If embedding fails, the in-app search returns 503 "assistant unavailable". The standalone RAG service falls back to BM25 keyword search instead. If generation fails, the user gets the matched timestamps without the LLM answer. `/readyz` reports each component separately.

**Q: How would you scale this to 10,000 users?**
Run focus detection in the browser (MediaPipe JS) so frames never leave the device. Then the server only gets small score updates. Move rate limits and sessions to Redis, run several stateless workers behind a load balancer, put the RAG service on its own autoscaled service, and use pgvector or FAISS once the corpus grows.

**Q: Security issues you fixed?**
Admin self-registration, session fixation (the session is now cleared on login), no limit on request size for webcam frames (now 4 MB), unvalidated task fields that caused 500s, completing a module that belongs to another course, user enumeration on "forgot password", and missing security headers. Production mode also refuses to start with a default `SECRET_KEY`.

## Real, measured metrics

From a shared 8-core dev machine, CPU only:
- 7,252 transcript chunks from 18 videos, 1024-dim
- Retrieval latency, median top-6: **302 ms → 3.1 ms** after pre-normalising (~98×)
- Focus check per 512×512 frame: Haar 45–67 ms, FaceLandmarker 14 ms
- C3D: 27.8 M parameters, ~390 ms per 16-frame clip on CPU
- 54 automated tests, 86% coverage

Reported, not re-measured here: ~90% C3D accuracy on DAiSEE.

## What I'd improve next

1. A retrieval evaluation set and recall@k in CI
2. Browser-side face detection for privacy and server cost
3. Streaming LLM responses; hybrid retrieval in the LMS as well
4. Alembic migrations and Redis for rate limits and sessions
5. Retrain C3D with class weighting and report macro-F1
