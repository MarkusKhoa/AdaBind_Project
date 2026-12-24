# public reproducibility checklist reproducibility checklist

This repository follows the seven repository checks described by Hoyt et al. in *public reproducibility checklist*.

| Check | Repository evidence | Current state |
|---|---|---|
| Root license | [`LICENSE`](LICENSE), MIT | Pass |
| Root README | [`README.md`](README.md) | Pass |
| Public issue tracker | [GitHub Issues](https://github.com/MarkusKhoa/AdaBind_Project/issues) | Pass |
| External permanent archive | [Zenodo record](https://zenodo.org/records/24065041) | Pending final upload |
| Installation documentation | [README installation section](README.md#3-installation) and [`environment.yml`](environment.yml) | Pass |
| Straight-forward installation | `conda env create -f environment.yml` followed by editable installation | Pass, verified by the user quickstart |
| External lint standard | Ruff configuration in [`pyproject.toml`](pyproject.toml) and CI workflow | Pass |

The archive row is deliberately marked as pending. The Zenodo record is reserved, while the complete release package
containing the large data, checkpoint and model-weight artifacts still has to be published. The repository does not
claim that the final manuscript results are archived until that upload is complete.

Run the local audit with:

```bash
python scripts/check_reproducibility.py
```

Use `--strict` for a release gate. It exits non-zero while the Zenodo archive remains pending.
