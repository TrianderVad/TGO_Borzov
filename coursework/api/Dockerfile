FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache HF_HUB_DISABLE_XET=1
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir sqlalchemy==2.0.44
COPY api api
COPY eval eval
COPY tests tests
CMD ["uvicorn","api.main:app","--host","0.0.0.0","--port","8000"]
