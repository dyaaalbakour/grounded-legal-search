.PHONY: install test data index testset run tune viewer label judge report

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

report:
	uv run gls-agreement
	uv run gls-report
