FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/preprocessing.py src/vercel_recommender.py src/__init__.py src/
COPY data/pantry_options.json data/
COPY models/vercel_meta.json.gz models/vercel_arrays.npz models/
COPY static/ static/
COPY app.py .

RUN chmod -R a+rX /app

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
