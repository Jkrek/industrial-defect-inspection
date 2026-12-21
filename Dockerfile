FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py inspection.py calibration.py index.html investigation.py council.py line_records.json localPanel.js ./
COPY benchmarks/investigations.json ./benchmarks/
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 10001
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/ready', timeout=2)"]
EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--threads", "2", "app:create_app()"]
