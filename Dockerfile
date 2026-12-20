# Gare Copilot web app. Build the slim data first:  gare-data demo   (creates ./demo, ~140 MB)
#   docker build -t gare-copilot .
#   docker run -p 7860:7860 -e GEMINI_API_KEY=... gare-copilot      ->  http://localhost:7860
# The same file runs as a Hugging Face Docker Space (port 7860, user 1000).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/home/user/.cache/huggingface HOME=/home/user

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch: ~200 MB instead of ~2 GB with CUDA
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user src ./src
RUN pip install ".[ml,app]"

USER user
# Bake the embedding model into the image, so the app starts without downloading it
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-small')"

COPY --chown=user app.py ./
COPY --chown=user demo ./demo

ENV GARE_DATA_DIR=/home/user/app/demo/data GARE_MODELS_DIR=/home/user/app/demo/models \
    GARE_OPEN_AS_OF=data GARE_DAILY_LLM_QUESTIONS=300
EXPOSE 7860
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "7860"]
