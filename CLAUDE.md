# Project: Ericsson — AI writing detector

## Stack
- Python 3.10+, numpy only at runtime; pytest + ruff for dev. No other deps without asking.
- Zero-dependency stdlib HTTP server on purpose (sandbox/deploy portability)

## Conventions
- snake_case; type hints on all signatures; f-strings only
- Logic returns values; only CLI/main code prints
- Label convention everywhere: 1/"ai" = AI, 0/"human" = human
- Every model change must be judged by `python evaluate.py` test-set numbers, never vibes
- Corrupted data files raise with clear messages — never silently return empty

## Commands
- Train/eval: python evaluate.py
- Serve: python server.py (localhost:8000)
- Test: python -m pytest · Lint: ruff check .

## Definition of done
- Tests + lint pass; eval report regenerated if the model changed
- Edge cases handled: short text, empty/corrupt files, missing model
- Honest verdict wording preserved — never remove the uncertainty language
