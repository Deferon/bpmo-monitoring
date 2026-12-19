FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.8.22
COPY requirements.txt requirements.lock ./
RUN uv pip install --system --no-cache -r requirements.txt -c requirements.lock
COPY . .
CMD ["python", "monitor.py", "--serve"]

