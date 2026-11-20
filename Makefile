IMAGE ?= cafa6:latest
GPU   ?= --gpus all

build:
	docker build -f docker/Dockerfile -t $(IMAGE) .

# JupyterLab on http://127.0.0.1:8888
lab:
	docker run --rm -it $(GPU) --shm-size=8g --name cafa6 -p 127.0.0.1:8888:8888 \
	  -v $(PWD)/Data:/workspace/Data:ro -v $(PWD)/src:/workspace/src \
	  -v $(PWD)/notebooks:/workspace/notebooks -v $(PWD)/artifacts:/workspace/artifacts \
	  -v $(PWD)/docs:/workspace/docs -v $(PWD)/tests:/workspace/tests -v $(PWD)/pyproject.toml:/workspace/pyproject.toml -v cafa6-cache:/cache $(IMAGE)

shell:
	docker run --rm -it $(GPU) --shm-size=8g \
	  -v $(PWD)/Data:/workspace/Data:ro -v $(PWD)/src:/workspace/src \
	  -v $(PWD)/notebooks:/workspace/notebooks -v $(PWD)/artifacts:/workspace/artifacts \
	  -v $(PWD)/docs:/workspace/docs -v $(PWD)/tests:/workspace/tests -v $(PWD)/pyproject.toml:/workspace/pyproject.toml -v cafa6-cache:/cache $(IMAGE) bash

gpu-check:
	docker run --rm $(GPU) $(IMAGE) python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# make test ARGS="tests/data -x"
test:
	docker run --rm $(GPU) --shm-size=8g \
	  -v $(PWD)/Data:/workspace/Data:ro -v $(PWD)/src:/workspace/src \
	  -v $(PWD)/tests:/workspace/tests -v $(PWD)/artifacts:/workspace/artifacts \
	  -v $(PWD)/pyproject.toml:/workspace/pyproject.toml \
	  -v cafa6-cache:/cache $(IMAGE) python -m pytest $(ARGS)
