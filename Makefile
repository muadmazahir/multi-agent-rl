PY_FILES = common.py iac.py coma.py ippo.py ippo_other_play.py mappo.py cross_play.py test_algorithms.py

# Do the necessary linting as part of CI
lint:
	poetry run ruff check $(PY_FILES) && poetry run ruff format --check $(PY_FILES)
	poetry run mypy --install-types --non-interactive --ignore-missing-imports $(PY_FILES) && poetry run pylint $(PY_FILES)

lint-fix:
	poetry run ruff check --fix $(PY_FILES) && poetry run ruff format $(PY_FILES)

test:
	poetry run python -m unittest -v
