# Analysis for the BenchSignal-26 paper

This code computes every number, table and figure in the paper, which is in preparation. The text of the paper is not here yet.

## Run

Needs `pip install -r requirements.txt` and the
[dataset](https://huggingface.co/datasets/charlesxjyang/benchsignal). No language model is called. From the root of the repository:

```bash
python -m paper.analysis.prepare --data data/hf --cache data/paper_cache --download
python -m paper.analysis.build --data data/hf --cache data/paper_cache
```

`build` writes LaTeX tables and one macro per number to `paper/generated/`, and figures to `paper/figures/`. It stops if the
data contradict a conclusion the paper states (`check_claims`). `prepare` fixes the version of the dataset (`REVISION`); change
it there to use newer data.

## Files

- `analysis/definitions.py`: what counts as cryo-EM, TEM and STEM, and which region a country belongs to.
- `analysis/prepare.py`: downloads the dataset and builds the two tables the analysis uses.
- `analysis/compute.py`: one function per result. `analysis/stats.py`: intervals, concentration index and standardization.
- `analysis/figures.py`, `analysis/build.py`: figures, tables and numbers.
- `analysis/worldmap.py`: country outlines for the maps, from Natural Earth (public domain) as packaged in [world-atlas](https://github.com/topojson/world-atlas). Its license is in
  `analysis/world/`.
- `analysis/validation.py`: scores the extraction against the reference annotations. The scores are in `data/validation.json`.
  The annotations themselves are not here, so redoing the scores means running the models on the test set again.
- `analysis/corpus_size.py`: counts the articles OpenAlex lists for each year, for the cost estimate. The counts are in
  `data/corpus_size.json`.

Vendor and instrument names come from `processing/taxonomy.py` and its dictionaries.
