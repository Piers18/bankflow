FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY bankflow ./bankflow
COPY frontend ./frontend
COPY models ./models
COPY reports ./reports
COPY data/examples ./data/examples
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "bankflow.api:app", "--host", "0.0.0.0", "--port", "8000"]
