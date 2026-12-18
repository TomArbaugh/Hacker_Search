# Docker image for Azure Container Apps (also runs on Hugging Face Spaces).
# Bakes the embedding model AND the prebuilt FAISS index into the image, so a
# cold start is just "boot + load from local disk into RAM" — no downloads,
# no embedding at runtime.
FROM python:3.11-slim

# HF Spaces runs containers as a non-root user with uid 1000. Set up its home
# and point all model caches there so the baked model persists in the image.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/home/user/.cache/huggingface \
    PORT=7860

WORKDIR /app

# Install deps first so this layer is cached across code changes.
COPY --chown=user requirements.txt .
# CPU-only PyTorch first: the default PyPI wheel bundles ~3 GB of CUDA
# libraries this CPU-only host never uses. sentence-transformers then sees torch
# already installed and keeps it. A smaller image means faster cold starts.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# The app user must own /app: importing config.py creates data/ in it.
RUN chown user /app
USER user

# Pre-download the embedding model into the image cache at build time. Only
# config.py is needed for this, so code changes don't re-download the model.
COPY --chown=user config.py .
RUN python -c "import config; from sentence_transformers import SentenceTransformer; SentenceTransformer(config.EMBED_MODEL)"
# The model is baked in, so never call the Hugging Face Hub at runtime (saves
# startup time and avoids its unauthenticated rate limits).
ENV HF_HUB_OFFLINE=1

# Copy the app + the prebuilt index (data/faiss_index must exist locally first).
# The baked index is the fallback; on Azure INDEX_DIR points at the shared
# Azure Files mount that the nightly job (update_index.py) keeps current.
COPY --chown=user . .

EXPOSE 7860

# 1 worker, single-threaded to avoid thread-safety issues with FAISS/BM25.
# --preload loads the app before forking so we see import errors in startup logs.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", \
     "--timeout", "120", "--preload", "app:app"]
