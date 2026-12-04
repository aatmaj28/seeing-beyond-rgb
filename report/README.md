# Final report

LaTeX source of the final report. Same template as the proposal: article class, 12pt, 1 inch margins.
**Limit: 9 pages, excluding references.** The current text fills exactly 9 pages, so any addition needs a matching cut.

## Structure

`main.tex` holds the preamble, title and bibliography and inputs one file per section from `sections/`.
The comparison table at the end of `sections/results.tex` holds the test results of all five models; if a
model is rerun, update its rows there and every number in the text that depends on them.

## Building

- **Overleaf:** upload the `report/` folder and compile `main.tex` with pdfLaTeX.
- **Locally:** `latexmk -pdf main.tex`, or `tectonic main.tex`.

Please rebuild and commit `main.pdf` together with your changes. Build files (`.aux`, `.log`, ...) are gitignored.

## Figures and references

- Put figures in `figures/` and include them with `\includegraphics{name.png}`.
- `python report/make_figures.py` (from the repository root) redraws the report figures at print size from
  `outputs/results/`. The sample strip also needs the local data cache.
- Add references to `references.bib`, and only ones you have checked against the published version.
- Macros: `\rgb`, `\allbands`, `\rgbidx` for the input modes, `\pair{A}{B}` for a pair of confused classes.
