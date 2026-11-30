IMAGE ?= cafa6:latest
GPU   ?= --gpus all
# Containers run as root by default, so files they write into artifacts/ belong to root. To write as
# yourself, run `make fix-perms` once, then pass USER_FLAG="--user $(id -u):$(id -g)" (GPU access works
# as non-root; the cafa6-cache volume and artifacts/ must be owned by you, which fix-perms does).
USER_FLAG ?=
# Data/ and artifacts/ are untracked and live in the main checkout; git worktrees share them.
MAIN := $(abspath $(shell git rev-parse --git-common-dir)/..)

build:
	docker build -f docker/Dockerfile -t $(IMAGE) .

# JupyterLab on http://127.0.0.1:8888
lab:
	docker run --rm -it $(GPU) --shm-size=8g --name cafa6 -p 127.0.0.1:8888:8888 \
	  -v $(MAIN)/Data:/workspace/Data:ro -v $(CURDIR)/src:/workspace/src \
	  -v $(CURDIR)/notebooks:/workspace/notebooks -v $(MAIN)/artifacts:/workspace/artifacts \
	  -v $(CURDIR)/docs:/workspace/docs -v $(CURDIR)/tests:/workspace/tests -v $(CURDIR)/pyproject.toml:/workspace/pyproject.toml -v cafa6-cache:/cache $(IMAGE)

shell:
	docker run --rm -it $(GPU) --shm-size=8g \
	  -v $(MAIN)/Data:/workspace/Data:ro -v $(CURDIR)/src:/workspace/src \
	  -v $(CURDIR)/notebooks:/workspace/notebooks -v $(MAIN)/artifacts:/workspace/artifacts \
	  -v $(CURDIR)/docs:/workspace/docs -v $(CURDIR)/tests:/workspace/tests -v $(CURDIR)/pyproject.toml:/workspace/pyproject.toml -v cafa6-cache:/cache $(IMAGE) bash

gpu-check:
	docker run --rm $(GPU) $(IMAGE) python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# One-time: hand artifacts/ and the cafa6-cache volume to the host user (needed for USER_FLAG).
fix-perms:
	docker run --rm -v $(MAIN)/artifacts:/a -v cafa6-cache:/c alpine chown -R $(shell id -u):$(shell id -g) /a /c

# Static check on the host (no Docker, seconds): `pip install ruff`; rules live in pyproject.toml.
lint:
	ruff check src tests

# make test ARGS="tests/data -x"
test:
	docker run --rm $(GPU) $(USER_FLAG) --shm-size=8g \
	  -v $(MAIN)/Data:/workspace/Data:ro -v $(CURDIR)/src:/workspace/src \
	  -v $(CURDIR)/tests:/workspace/tests -v $(MAIN)/artifacts:/workspace/artifacts \
	  -v $(CURDIR)/pyproject.toml:/workspace/pyproject.toml -v $(CURDIR)/Makefile:/workspace/Makefile:ro \
	  -v cafa6-cache:/cache $(IMAGE) python -m pytest $(ARGS)

# ---------------------------------------------------------------------------------------------
# make submission: Data/ -> validated submission file (US1), one command, no orchestrator module.
#
#   make submission                       # defaults below (Homology + MLP(ProtT5), Test superset)
#   make submission SOURCE=prott5 OUT=artifacts/test_superset/submission.tsv THREADS=8
#
# Variables (paths are relative to /workspace inside the container):
#   SOURCE   source name of the MLP/embeddings; must match the names inside CONFIG (default prott5)
#   CONFIG   JSON for `cafa6.submission` (hits, weights, models, embeddings under the "predictor" key)
#   OUT      submission file to write
#   THREADS  DIAMOND threads;  SPLIT_SEED  seed of the Cluster split
# The steps run in this order and `make` stops at the first failing one:
#   1. folds         Cluster split of the Train set (skipped when artifacts/split/folds.tsv exists)
#   2. embeddings    ProtT5 for the Train set and the Test superset (resumable through the sha1 cache)
#   3. homology      DIAMOND per fold (validation hits) and Test superset vs Train (self hits dropped, ADR 0002)
#   4. ensemble fit  out-of-fold MLPs, final MLP on all Train, pooled blend weights (fit_final)
#   5. submission    `cafa6.submission --predictor ...`; it validates the written file with
#                    validate_submission and exits non-zero on any problem, so a bad file fails the make.
# Needs a GPU and hours for the full Data/ (embedding extraction dominates); `make test` runs the same
# chain on ~50 synthetic proteins with fake embeddings (real ProtT5 extraction is NOT part of that test).
# Regenerating the real Test superset submission is ticket 22, not this target.
# ---------------------------------------------------------------------------------------------
SOURCE     ?= prott5
CONFIG     ?= configs/ticket14_ensemble.json
OUT        ?= artifacts/test_superset/submission.tsv
THREADS    ?= 4
SPLIT_SEED ?= 0
RUN = docker run --rm $(GPU) $(USER_FLAG) --shm-size=8g --ulimit nofile=65536 -e PYTHONPATH=/workspace/src \
	  -v $(MAIN)/Data:/workspace/Data:ro -v $(CURDIR)/src:/workspace/src -v $(CURDIR)/configs:/workspace/configs:ro \
	  -v $(MAIN)/artifacts:/workspace/artifacts -v $(CURDIR)/pyproject.toml:/workspace/pyproject.toml \
	  -v cafa6-cache:/cache $(IMAGE)

.PHONY: submission
submission:
	$(RUN) bash -c 'test -f artifacts/split/folds.tsv || python -c "from cafa6.split import build_cluster_split; build_cluster_split(\"Data/Train/train_sequences.fasta\", \"artifacts/split\", seed=$(SPLIT_SEED))"'
	$(RUN) python -m cafa6.prott5.extract --fasta Data/Train/train_sequences.fasta --out artifacts/embeddings/train_$(SOURCE) --dash-root artifacts/training
	$(RUN) python -m cafa6.prott5.extract --fasta Data/Test/testsuperset.fasta --out artifacts/embeddings/test_$(SOURCE) --dash-root artifacts/training
	$(RUN) python -m cafa6.homology --data-dir Data --folds artifacts/split/folds.tsv --hits-dir artifacts/homology --threads $(THREADS)
	$(RUN) python -m cafa6.ensemble.oof --emb-dir artifacts/embeddings/train_$(SOURCE) --name $(SOURCE)
	$(RUN) python -m cafa6.ensemble.fit_final mlp --emb-dir artifacts/embeddings/train_$(SOURCE) --name $(SOURCE)
	$(RUN) python -m cafa6.ensemble.fit_final weights --sources $(SOURCE)
	$(RUN) python -m cafa6.testsuperset --data-dir Data --out artifacts/test_superset/hits.tsv.gz --threads $(THREADS)
	$(RUN) python -m cafa6.submission --data-dir Data --output $(OUT) --config $(CONFIG) --predictor cafa6.testsuperset:build_ensemble_predictor
