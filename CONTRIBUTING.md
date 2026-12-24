# Contributing and reporting issues

AdaBind uses GitHub Issues for reproducibility reports, installation problems and proposed changes.

When reporting a problem, include the commit SHA, operating system, Python version, Conda environment export, command
that was run, and the smallest relevant log excerpt. Do not attach datasets, checkpoints or foundation-model weights
to an issue. Use the release manifest and the external artifact links in the README to identify those inputs.

Code changes should keep the package installable with `pip install -e .`, preserve the synthetic test suite, and pass
the repository lint command.

```bash
python -m pip install -e ".[dev]"
ruff check src scripts tests
python -m pytest -q tests/
```

Please open an issue at <https://github.com/MarkusKhoa/AdaBind_Project/issues> before starting a large change so that
the expected reproduction target and data provenance remain explicit.
