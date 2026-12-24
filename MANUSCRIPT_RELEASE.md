# Manuscript release

The manuscript source of record is maintained in the Overleaf Git repository.

- Overleaf repository `https://git.overleaf.com/6ab524fe31fdcef96ab48c0c`
- Current manuscript commit `bb2550f`
- GitHub source commit associated with this release `a7f96a8`
- Main JCheminf PDF checksum `1ce93d93d8dc2b9ad26ddb66912a529b1b324d88b86b027c5291a21aa8f7da8f`
- Supplementary JCheminf PDF checksum `b43b2ba96fb9a56292d5bfaab2ac17fc35fa93c8e293e95435d4c5fb01c50d42`

The manuscript repository is separate from the code repository because the Overleaf project contains generated LaTeX
artifacts and journal-specific source files. The official reproduction bundle links both repositories through
`release_manifest.json`.

To compile the manuscript from the Overleaf checkout, run the following from its root.

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main_jcheminf.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error main_ncomms.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary_jcheminf.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary_ncomms.tex
```
