IMAGE ?= cafa6:latest
GPU   ?= --gpus all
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

# make test ARGS="tests/data -x"
test:
	docker run --rm $(GPU) --shm-size=8g \
	  -v $(MAIN)/Data:/workspace/Data:ro -v $(CURDIR)/src:/workspace/src \
	  -v $(CURDIR)/tests:/workspace/tests -v $(MAIN)/artifacts:/workspace/artifacts \
	  -v $(CURDIR)/pyproject.toml:/workspace/pyproject.toml \
	  -v cafa6-cache:/cache $(IMAGE) python -m pytest $(ARGS)
