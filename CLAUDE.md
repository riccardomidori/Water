# Project: ELTEK

This project handles water consumption data to find leaks and prepare for a energy-disaggregation in order to find appliances based on water usage. 

## Setup

- uv: This project uses uv to run the code (es uv run daily_run.py) and to handle the dependencies
- Virtual environment: `source .venv/bin/activate`

## Commands

- `uvx ruff format && uvx ruff clean` - format and clean code
- `uv run xxxx.py` - run a script
- `uv sync` - sync the dependencies
- `uv add xxxx` - add a dependency
- `uv remove xxxx` - remove a dependency

Run `uv ruffx format` before committing.

## Project Structure

- `run.py` — entry point (`uv run run.py analyze|validate|synthetic|simulate|fleet|report|appliances|weusedto|mqtt|devices`)
- `water/` — application source code (installed editable by `uv sync`)
  - `core/` — pipeline config (dataclasses), logging setup, Pydantic models
  - `sources/` — MongoDB/export loader, diaries & household surveys, device registry
  - `analysis/` — preprocess, events, classify, leaks, insights, evaluation, pipeline, synthetic, simulation
  - `reporting/` — console output (logging), file writer, plots
  - `mqtt/` — AWS IoT client that stores sensor readings in MongoDB
- `tests/` — pytest (`uv run pytest -q`)
- `legacy/` — old exploration scripts and MySQL config (not maintained)
- `docs/` — methodology and validation
- `data/` — Files.
- `log/` — Logging files
- `output/` — Output files

## Coding Conventions

- Type hints on all function signatures — parameters and return types
- Use `from __future__ import annotations` at the top of every module
- Pydantic models for all API input/output — never pass raw dicts across boundaries
- Use `pathlib.Path` instead of `os.path`
- f-strings for string formatting (no .format() or % formatting)
- Docstrings on public functions using Google style

```python
def get_item(item_id: int, db: Session) -> Item:
    """Fetch a single item by ID.

    Args:
        item_id: The item's primary key.
        db: Database session.

    Returns:
        The matching Item.

    Raises:
        NotFoundError: If no item matches the ID.
    """
```

## Database

- MongoDB
- Use pymongo to connect to the database

## Error Handling

- use logger.exception() for unexpected exceptions 
- Never return error details from unhandled exceptions in production responses

## Git

- Conventional commits: feat:, fix:, chore:
- Run the full check before committing: `uvx ruff format && uvx ruff check`

## Do NOT

- Do not use `import *`
- Do not use `objects.raw()` or raw SQL — use the repository layer
- Do not use `print()` — use the configured `logging` module
- Do not use `*` imports