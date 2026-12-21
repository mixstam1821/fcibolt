# fcibolt service image (CPU: forecasting needs no GPU; train on a GPU machine and copy the run here)
#   docker build -t fcibolt .
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# CPU-only PyTorch: ~200 MB instead of several GB
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
# fcicube from PyPI, or from GitHub until it is published there
RUN pip install "fcicube[all]" || pip install "fcicube[all] @ https://github.com/mixstam1821/fcicube/archive/refs/heads/main.zip"
COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
RUN pip install /src && useradd -m -u 1000 fcibolt && mkdir -p /data /work /config && chown fcibolt /data /work
USER fcibolt
WORKDIR /work
ENTRYPOINT ["fcibolt"]
CMD ["--help"]
