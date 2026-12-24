# User quickstart

The smoke reproduction requires two actions after installing Conda.

```bash
git clone https://github.com/MarkusKhoa/AdaBind_Project.git
cd AdaBind_Project
bash scripts/user_quickstart.sh data/AdaBind_data_v1.tar.gz
```

The script creates or updates the `AdaBind` environment, installs the package, extracts the release data, checks the
language audit, validates split integrity, checks the data layout, runs the reproducibility checklist and Ruff, and
runs the synthetic test suite.

The current raw-input archive validates the data-loading and recomputation tier. The final-inference and manuscript
tiers require the checkpoint, feature-store, cache and baseline bundles from the Drive or Zenodo release. Run the same
script after those bundles have been unpacked into the data root, then use `scripts/check_release.py --strict` as the
final gate.

The dataset audit returns a warning status for the documented exact sequence shared by TestSet300 and TestSetNew46.
The quickstart accepts this known caveat and continues with the remaining checks.
