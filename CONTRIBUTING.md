# Development

Use Python 3.13 or newer; CI checks 3.13 and 3.14.
`pyproject.toml` is the project configuration, `.python-version` selects the development baseline, and `uv.lock` pins dependencies.

```sh
uv sync --extra dev --extra test
uv run pre-commit install
uv run pre-commit run --all-files
uv run python -B -m unittest discover -s tests -q
```

Ruff is the shared Python formatter and linter, including tests. It also checks modern typing syntax (`T | None`, built-in collections and current generic syntax).
Run `uv run ruff check --fix .` and `uv run ruff format .` to apply the standard.
The pre-commit hooks use the same locked tools as CI.

New public records, family contracts, and calendar/migration input models pass strict mypy checks (`uv run mypy`). The legacy simulator is not yet fully type-checked; extend the checked files as modules acquire typed boundaries rather than hiding errors with blanket ignores.
Validate scenario data before rollout and test input mistakes without a model API call.
Run the existing acceptance suite and a relevant local smoke command; neither requires model API calls.

Keep task rules executable, records small, and code documentation focused on semantics. See [the supervision contract](docs/supervision-contract.md) before adding a family.

Keep generated datasets, rollouts, training outputs and downloads under the ignored `artifacts/` directory. Preserve only small, purposeful regression fixtures in `tests/fixtures/`. Publish audited experiment bundles to the private HF repository and add revision-pinned links to reports; see [artifact storage](docs/runs/README.md).
