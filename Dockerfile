# syntax=docker/dockerfile:1
# Learnova LMS image.
#   docker build -t learnova .                      # core: web app + RAG + OpenCV focus (~small)
#   docker build -t learnova:ml --build-arg WITH_ML=1 .   # + MediaPipe landmarks + PyTorch C3D (CPU)

ARG PYTHON_VERSION=3.12

# ---------- builder: install wheels into /install, keep build tools out of the runtime
FROM python:${PYTHON_VERSION}-slim AS builder
ARG WITH_ML=0
WORKDIR /build
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
# CPU-only torch wheel: the default Linux wheel pulls several GB of CUDA libraries.
RUN if [ "$WITH_ML" = "1" ]; then \
      pip install --no-cache-dir --prefix=/install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir --prefix=/install -r requirements-ml.txt && \
      python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', '/build/face_landmarker.task')"; \
    else touch /build/face_landmarker.task.skip; fi

# ---------- runtime
FROM python:${PYTHON_VERSION}-slim
ARG WITH_ML=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=5000
# libgomp: OpenMP for OpenCV/torch. libgl/libglib only needed by MediaPipe's OpenCV build.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
      $( [ "$WITH_ML" = "1" ] && echo libgl1 libglib2.0-0 ) \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY --from=builder /build/face_landmarker.task* /app/deep_learning/models/
COPY lms ./lms
COPY deep_learning ./deep_learning
COPY public ./public
COPY app.py ./
# Large assets (embeddings.joblib, C3D checkpoint, videos) are mounted at runtime,
# see docker-compose.yml, so code-only rebuilds stay fast.
RUN mkdir -p /app/data && chown -R app /app/data
USER app
ENV FACE_LANDMARKER_MODEL=/app/deep_learning/models/face_landmarker.task \
    DATABASE_URL=sqlite:////app/data/lms.db
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/healthz').status==200 else 1)"
# One worker, many threads: per-user focus state and the shared C3D model live in
# process memory, and create_all()/seeding must run exactly once. Scale with --threads.
# --timeout 120 > the 60 s LLM generation timeout so gunicorn doesn't kill a slow answer.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 8 --timeout 120 --access-logfile - app:app"]
