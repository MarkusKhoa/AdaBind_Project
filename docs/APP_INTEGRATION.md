# Application integration

`pbind.Predictor` provides residue-level predictions from an amino-acid sequence, an ESMFold-format PDB structure and
the frozen AdaBind checkpoints.

```python
from pbind import Predictor

predictor = Predictor("data/final_model", weights_dir="model_weights", profile="final")
result = predictor.predict(sequence, "small", pdb=pdb_text)
```

The supported binding types are `metal`, `nuclear` and `small`. The `nuclear` output is the merged DNA/RNA benchmark
task. Separate DNA and RNA evaluation is available in the analysis scripts and notebooks.

The returned dictionary contains the cleaned sequence, task, profile, threshold, residue probabilities, thresholded
binding residues, per-residue pLDDT values and warnings. The predictor validates checkpoint hashes against
`final_model/manifest.json`.

## Inputs

- The sequence must contain the 20 standard amino acids and be at most 1,000 residues long.
- The PDB must contain a chain whose sequence exactly matches the input sequence.
- `model_weights/` must contain ESM-2, ProtT5 and ESM-IF1 for the `final` profile.
- `final_model/` must contain the frozen checkpoints and manifest.

ESM-IF1 embeddings can be computed outside the application process with `scripts/esmif_embed.py` and supplied through
the `embeddings` argument. This is useful when the application environment does not include the fair-esm stack.

## Reproducibility

Run `scripts/verify_installation.py` with the final-model, foundation-model and golden-set directories before serving
predictions. The verification checks model hashes, embedding shapes and golden-set predictions.
