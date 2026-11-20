FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl wget ca-certificates build-essential tini \
    && rm -rf /var/lib/apt/lists/*

# Homology search tools (static binaries)
RUN curl -fsSL https://github.com/bbuchfink/diamond/releases/download/v2.1.10/diamond-linux64.tar.gz \
        | tar -xz -C /usr/local/bin diamond \
 && curl -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz \
        | tar -xz -C /opt && ln -s /opt/mmseqs/bin/mmseqs /usr/local/bin/mmseqs

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# pip upgrades torch beyond the base image's pin; the base image's torchvision/torchaudio
# then no longer match and break `import transformers`. This project does not use them.
RUN pip uninstall -y torchvision torchaudio

WORKDIR /workspace
EXPOSE 8888
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--ServerApp.token=", "--ServerApp.password="]
