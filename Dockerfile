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
# Serial, and `make install`, which is exactly what upstream's own
# Dockerfile-debian-slim does. A parallel build fails here: the makefile
# recurses into src/qhull to build libqhull.a without declaring it as a
# prerequisite of the link step, so with -j the link starts before the
# library exists. On a multi-core builder that loses the race every time, and
# the error is invisible in the log because the interleaved output of the
# parallel jobs buries it -- the build simply reports "Leaving directory" and
# stops. The few seconds a serial build costs are worth not debugging that
# again.
#
# The build is deliberately NOT allowed to fail the image. fpocket backs one
# tool out of thirty, and the first attempt at this stage took the whole API
# down with it: the Academy and twelve working tools could not deploy because
# an optional binary would not compile. `tools_pocket.available()` reports its
# absence, /pockets/status serves that to the page, and the route refuses with
# an explanation rather than falling back to the geometric finder that was
# measured at 6 to 11 angstrom. A missing binary is therefore visible and
# contained, which a blocked deploy is not.
#
# `collect` is what the runtime stage copies: it holds the binary when the
# build worked and is empty when it did not, so COPY always succeeds.
WORKDIR /src/fpocket
RUN mkdir -p /collect \
    && git clone --depth 1 --branch 4.2.2 \
         https://github.com/Discngine/fpocket.git /src/fpocket \
    && (make && make install || echo "fpocket build FAILED, continuing without it") \
    && (cp /usr/local/bin/fpocket /collect/ 2>/dev/null \
        || cp /src/fpocket/bin/fpocket /collect/ 2>/dev/null \
        || echo "no fpocket binary produced") \
    && ls -l /collect

# ── runtime image ─────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# fpocket, when the stage above managed to build it. It links -lm, libstdc++
# and a static molfile plugin; upstream's makefile has -lnetcdf commented out,
# so netcdf is a build-time dependency only. Copying the directory rather than
# the file means a failed fpocket build cannot fail the image.
COPY --from=fpocket-build /collect/ /usr/local/bin/

# System libraries required by RDKit / Open Babel rendering, plus libstdc++
# for the fpocket binary copied in above
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    libgomp1 \
    ca-certificates \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    # Say in the build log whether fpocket is actually runnable in this image,
    # rather than finding out on the first request. It must not fail the
    # build: the route reports its own absence, and one optional tool is not
    # worth blocking the other twenty-nine.
    && (fpocket 2>&1 | grep -qi fpocket \
        && echo "fpocket: present and runnable" \
        || echo "fpocket: NOT AVAILABLE in this image; /pockets will say so")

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
