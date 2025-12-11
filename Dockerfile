FROM python:3.11-slim

WORKDIR /app
COPY requirement.txt .
RUN pip install --no-cache-dir -r requirement.txt

COPY . .

ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow/mlflow.db
ENV MLFLOW_ARTIFACT_URI=/app/mlflow/artifacts

# default to running the flow (but you can override at docker run)
CMD ["python", "src/flow.py"]