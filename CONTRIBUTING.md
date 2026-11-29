# Contributing

Thanks for helping improve this project.

## Setup
```bash
pip install -r requirements.txt
make all        # build charts, diagrams, images, comparisons, index and run checks
make test       # run the project checks (tests)
```

## Adding a chart or diagram
1. Add a function to `generate_charts.py`, `generate_diagrams.py` or `generate_comparisons.py`.
2. Register it in the `CHARTS` or `DIAGRAMS` list at the bottom of that file.
3. Run `make all` and check the new PNG with `verify_outputs.py`.
4. Look at the image yourself. A non-blank file is not the same as a correct layout.

The notebook (`keras_nlp_viz.ipynb`) finds images by folder pattern, so new PNGs appear without edits.

## Rules
- Keep the project flat: no sub-folders.
- Label any chart whose data is synthetic or illustrative in its title.
- Do not add numbers you did not measure. Mark them as illustrative or leave them out.
- Notebook code cells must run without error, with or without a GPU or optional libraries.
- Source-only language files must say so in `LANGUAGE_STATUS.md`.

## Pull requests
- One topic per pull request.
- Include the commands you ran and what changed in `CHANGELOG.md`.
