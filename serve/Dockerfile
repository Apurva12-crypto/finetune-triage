FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
WORKDIR /app
RUN pip install --no-cache-dir "transformers>=4.44" fastapi "uvicorn[standard]" pydantic
COPY app.py .
ENV BACKEND=hf MODEL_DIR=/models/merged MAX_BATCH=16 MAX_WAIT_MS=8
EXPOSE 8000
# mount the merged model: docker run --gpus all -p 8000:8000 -v $PWD/merged:/models/merged <image>
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
