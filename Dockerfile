# Start from a small Linux system with Python 3.13
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/app/.cache/huggingface

# Install the packages (CPU-only PyTorch first, because the default is far bigger)
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Run as a normal user instead of the all-powerful root user
RUN useradd --create-home appuser && chown appuser /app
USER appuser

# Download the model and create the embeddings while building
COPY --chown=appuser data/documents.json data/
COPY --chown=appuser src/embeddings.py src/
RUN python src/embeddings.py

# Copy the rest of the code and use the saved model from now on
COPY --chown=appuser src/ src/
ENV HF_HUB_OFFLINE=1

EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
