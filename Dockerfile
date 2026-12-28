FROM python:3.14.2-slim
RUN apt-get update && apt-get install -y libgomp1
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src ./src
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
