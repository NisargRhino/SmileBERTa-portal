# ── fpocket build stage ───────────────────────────────────────────────────
# fpocket is neither on PyPI nor in the Debian archive, so it is compiled from
# source. That happens in this stage, which is discarded: only the binary is
# copied into the runtime image below, so build-essential (~200 MB) and the
# source tree never ship.
#
# Pinned to a release tag, not a branch. A pocket finder that silently changed
# its scoring between deploys would invalidate every docking box anyone had
# saved off the back of it.
FROM debian:bookworm-slim AS fpocket-build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ca-certificates \
    libnetcdf-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch 4.2.2 \
      https://github.com/Discngine/fpocket.git /src/fpocket \
    && make -C /src/fpocket -j"$(nproc)" \
    && test -x /src/fpocket/bin/fpocket

# ── runtime image ─────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# fpocket, built above. It links -lm, libstdc++ and a static molfile plugin;
# upstream's makefile has -lnetcdf commented out, so netcdf is a build-time
# dependency only and no netcdf runtime package is needed here.
COPY --from=fpocket-build /src/fpocket/bin/fpocket /usr/local/bin/fpocket

# System libraries required by RDKit / Open Babel rendering, plus libstdc++
# for the fpocket binary copied in above
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    libgomp1 \
    ca-certificates \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    # Prove the binary actually runs in this image rather than finding out on
    # the first request. fpocket exits non-zero when given no arguments, so
    # the banner is what is checked. A build that cannot run fpocket should
    # fail here, not ship a tool that 500s.
    && fpocket 2>&1 | grep -qi fpocket

# AutoDock Vina 1.2.7 (official static binary)
ADD https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64 /usr/local/bin/vina
RUN chmod +x /usr/local/bin/vina

# PyTorch CPU-only first (much smaller than the CUDA build)
RUN pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements-render.txt .
RUN pip install --no-cache-dir -r requirements-render.txt

# Bake the Hugging Face models into the image so cold starts don't re-download them
ENV HF_HOME=/app/.hf
RUN python -c "from transformers import RobertaForMaskedLM, RobertaTokenizer; \
[(RobertaTokenizer.from_pretrained(m), RobertaForMaskedLM.from_pretrained(m)) for m in ('NisargRhino/drug-classification', 'NisargRhino/protein-models')]"

COPY . .

ENV PYTHONUNBUFFERED=1 MODEL_CACHE_SIZE=1 OMP_NUM_THREADS=1
EXPOSE 10000

# One worker (jobs + model cache live in-process), threads so polling works during docking
CMD ["gunicorn", "app:app", "--workers", "1", "--worker-class", "gthread", "--threads", "4", "--timeout", "300", "--bind", "0.0.0.0:10000"]
