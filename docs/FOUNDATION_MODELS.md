# Foundation-model inputs

AdaBind uses four foundation models. Hugging Face downloads can populate the ESM-2 and ProtT5 directories on first
use. ESM-IF1 uses the `fair-esm` loader. ESMFold weights are needed for new-protein structure prediction. The benchmark
release already contains the ESMFold structures used for TestSet300 and TestSetNew46.

## Expected local layout

```text
model_weights/
├── esmfold_v1/
├── esm2_t33_650M_UR50D/
├── prot_t5_xl_half_uniref50-enc/
└── esm_if1/
    └── esm_if1_gvp4_t16_142M_UR50.pt
```

The application loader resolves these directories from `--weights-dir`. Feature builders also accept the model hub
names when a local directory is absent.

## Sources and download behavior

| Model | Source identifier | Used for | Download path |
|---|---|---|---|
| ESM-2 | `facebook/esm2_t33_650M_UR50D` | sequence embeddings | `transformers` or `huggingface_hub` |
| ProtT5-XL | `Rostlab/prot_t5_xl_half_uniref50-enc` | V3 nuclear and small-molecule members | `transformers` and SentencePiece |
| ESM-IF1 | `esm_if1_gvp4_t16_142M_UR50` | backbone embeddings | `fair-esm` model loader or the local `.pt` file |
| ESMFold | `facebook/esmfold_v1` | structures for new proteins | `transformers` ESMFold loader |

For the benchmark, ESMFold is not downloaded during feature recomputation because the release supplies the structures
under `data/zenodo_adabind_data_v1/structures/esmfold/`. ESM-2 is downloaded automatically by
`scripts/precompute_features.py` when the `ESM` block is missing. ProtT5 is downloaded when `--groups PROTT5` is
requested. ESM-IF1 requires the separate environment used by `scripts/esmif_embed.py`.

## Reproducible download commands

```bash
python - <<'PY'
from transformers import AutoModel, AutoTokenizer

AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D").save_pretrained(
    "model_weights/esm2_t33_650M_UR50D"
)
AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D").save_pretrained(
    "model_weights/esm2_t33_650M_UR50D"
)
PY

python - <<'PY'
from transformers import T5EncoderModel, T5Tokenizer

T5Tokenizer.from_pretrained("Rostlab/prot_t5_xl_half_uniref50-enc").save_pretrained(
    "model_weights/prot_t5_xl_half_uniref50-enc"
)
T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_half_uniref50-enc").save_pretrained(
    "model_weights/prot_t5_xl_half_uniref50-enc"
)
PY

python scripts/esmif_embed.py --weights \
    model_weights/esm_if1/esm_if1_gvp4_t16_142M_UR50.pt \
    --golden-dir golden_set --out-dir golden_embeddings
```

The first two commands require Internet access to Hugging Face. The ESM-IF command requires the fair-esm environment
described in `scripts/esmif_embed.py`. For an offline release, download the files once, record their SHA-256 values in
`model_weights/MANIFEST.json`, and distribute that directory through Zenodo.

## V3 notebooks

The V3 search and three-seed bagging procedures are implemented in `notebooks/09_NUCLEAR_V3_improve_colab.ipynb` and
`notebooks/10_SMALL_V3_improve_colab.ipynb`. Re-running them requires the raw data, feature/cache artifacts and the
foundation-model embeddings. Saved V3 member predictions and final decisions can be reused from the Drive or Zenodo
release without rerunning the search.
