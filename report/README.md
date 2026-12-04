# Final report

LaTeX source of the final report. Same template as the proposal: article class, 12pt, 1 inch margins.
**Limit: 9 pages, excluding references.**

## Who writes what

Each section is its own file in `sections/`, so we can write in parallel without merge conflicts.
Edit only your own files (or your own subsection in `results.tex`).

| File | Owner | Status |
|------|-------|--------|
| `abstract.tex` | everyone, written last | TODO |
| `introduction.tex` | Akhilan | written (backup by Aatmaj) |
| `dataset.tex` | Aatmaj | written |
| `methods_lr_svm.tex` | Akhilan | written (backup by Aatmaj) |
| `methods_dnn.tex` | Varun | TODO |
| `methods_cnn.tex` | Aatmaj | written |
| `results.tex` | LR/SVM: Akhilan, DNN and band ablation: Varun, CNN: Aatmaj | CNN and LR/SVM written (LR/SVM backup by Aatmaj), DNN and ablation TODO |
| `discussion.tex` | Aatmaj | written, except the comparison with the other models |
| `conclusion.tex` | Varun | TODO |

Red `todolist` blocks and red `TBD` cells are placeholders: replace them with your text and numbers.
Add your rows to the comparison table at the end of `results.tex` (Table "Test accuracy and macro F1 of
every model and input mode").

## Building

- **Overleaf:** upload the `report/` folder and compile `main.tex` with pdfLaTeX.
- **Locally:** `latexmk -pdf main.tex`, or `tectonic main.tex`.

Please rebuild and commit `main.pdf` together with your changes. Build files (`.aux`, `.log`, ...) are gitignored.

## Figures and references

- Put figures in `figures/` and include them with `\includegraphics{name.png}`.
- `python report/make_figures.py` (from the repository root) redraws the CNN figures at print size from
  `outputs/results/`. The sample strip also needs the local data cache.
- Add references to `references.bib`, and only ones you have checked against the published version.
- Macros: `\rgb`, `\allbands`, `\rgbidx` for the input modes, `\pair{A}{B}` for a pair of confused classes.
