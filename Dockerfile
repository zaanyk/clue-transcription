# Lean CUDA image for RunPod Serverless + faster-whisper large-v3-turbo
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    WHISPER_MODEL=large-v3-turbo \
    WHISPER_DEVICE=cuda \
    WHISPER_COMPUTE_TYPE=float16 \
    WHISPER_BEAM_SIZE=1 \
    WHISPER_MODELS_DIR=/models \
    HF_HOME=/models/huggingface \
    PIP_NO_CACHE_DIR=1

WORKDIR /

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    ffmpeg \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /requirements.txt
RUN pip3 install --upgrade pip && pip3 install -r /requirements.txt

# The model is part of the image: a new worker must not download 1.6 GB while a call waits.
RUN python -c "import os; from faster_whisper import download_model; m = os.environ['WHISPER_MODEL']; download_model(m, output_dir='/models/' + m)" \
    && test -s "/models/${WHISPER_MODEL}/model.bin" \
    && rm -rf /models/huggingface "/models/${WHISPER_MODEL}/.cache"

COPY handler.py /handler.py
COPY rp_handler.py /rp_handler.py
COPY whisper_engine.py /whisper_engine.py

CMD ["python", "-u", "/handler.py"]
