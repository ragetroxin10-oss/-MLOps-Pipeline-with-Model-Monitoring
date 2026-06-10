FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/production/model.json

WORKDIR /app

COPY pyproject.toml README.md requirements-ci.txt ./
COPY src ./src

RUN pip install --no-cache-dir -r requirements-ci.txt

RUN python -m mlops_churn.data --output data/churn.csv --rows 3000 \
    && python -m mlops_churn.train --data data/churn.csv --promote

EXPOSE 8000

CMD ["uvicorn", "mlops_churn.api:app", "--host", "0.0.0.0", "--port", "8000"]

