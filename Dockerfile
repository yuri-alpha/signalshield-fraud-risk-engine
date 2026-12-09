FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY api.py train.py ./
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-deps .

# Build the reproducible synthetic model artifact into the image.
RUN python train.py --rows 20000 --seed 2026 --output-dir /app/artifacts

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
