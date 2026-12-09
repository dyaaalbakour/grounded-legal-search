.PHONY: install test data index testset run tune viewer label judge judge-variants report agent chat

# The test-set question `make agent` asks; override with make agent Q=q27.
Q ?= q19

install:
	uv sync

test:
	uv run pytest -q

data:
	uv run gls-data

index: data
	uv run gls-index

testset:
	uv run gls-build-testset

run:
	uv run gls-run

tune:
	uv run gls-tune

viewer:
	uv run gls-viewer

label:
	uv run gls-label

judge:
	uv run gls-judge

judge-variants:
	uv run gls-judge-variants

report:
	uv run gls-agreement
	uv run gls-report

agent:
	uv run gls-agent --qid $(Q)

chat:
	uv run gls-agent
