IMAGE ?= ghcr.io/$(USER)/minimax-h3-template
TAG   ?= latest

.DEFAULT_GOAL := help

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[1;34m%-10s\033[0m %s\n", $$1, $$2}'

build: ## Build the image (Linux host; on Apple Silicon let GitHub Actions do it)
	docker build --platform linux/amd64 -t $(IMAGE):$(TAG) .

push: build ## Build and push
	docker push $(IMAGE):$(TAG)

run: ## Run locally (NVIDIA GPU + nvidia-container-toolkit), data in ./.volume
	docker run --rm -it --gpus all -p 8188:8188 \
		-v $(PWD)/.volume:/workspace --env-file .env $(IMAGE):$(TAG)

check: ## Lint scripts, compile Python, build the workflow with sample LoRAs
	@command -v shellcheck >/dev/null && shellcheck -S warning -x bootstrap.sh scripts/*.sh || echo "shellcheck not installed, skipping"
	@python3 -m py_compile scripts/*.py && echo "python: compiles"
	@python3 scripts/selftest.py

.PHONY: help build push run check
