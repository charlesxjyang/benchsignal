<p align="center"><img src="assets/benchsignal_word.png" width="240" alt="BenchSignal"></p>

# BenchSignal

BenchSignal is a dataset of the scientific instruments used in published research: what was used, who made it, and in
which paper. Language models read the full text of open-access articles and list every instrument, with a supporting
quote for each.

This repository holds the code that builds the dataset, the mapping of vendor and instrument names, and the paper.

- **Paper:** [`paper/main.pdf`](paper/main.pdf)
- **Dataset:** [`charlesxjyang/benchsignal`](https://huggingface.co/datasets/charlesxjyang/benchsignal) on Hugging Face.
  It is private until the paper is released.
- **Website:** [benchsignal.com](https://benchsignal.com/)

## What is in v0.1

Version 0.1 covers articles published in 2026 and listed in [OpenAlex](https://openalex.org/), in the physical, life and
health sciences. Mathematics, computer science, nursing and health professions are left out.

| | |
|---|---:|
| Articles in scope | 2.24 million |
| Articles read in full text | 1,616,197 (72.1%) |
| Mentions of instruments, software and facilities | 10.21 million |
| Instruments and accessories the authors used themselves | 4.79 million |

`data/2026/` has two tables, joined by `work_id`:

- **`papers`:** one row per article, with its field, journal, countries, institutions and funders.
- **`mentions`:** one row per item in an article, with its type, vendor and model as printed, whether the authors used it
  (`usage_role`), the quote that supports it (`evidence`), and which language model read the paper (`model`).

`raw/2026/` has the tables before duplicates are merged, including articles whose full text could not be read. All
columns are described in Appendix C of the paper and in
[`DATASET_SCHEMA.md`](instrument_dataset/v1/DATASET_SCHEMA.md).

## Use the data

```bash
pip install -r requirements.txt
```

While the dataset is private, log in first with `hf auth login`. Run this from the root of the repository. It counts
papers per vendor in the first ten of 123 shards:

```python
import duckdb
from huggingface_hub import snapshot_download
from processing.taxonomy import Taxonomy

path = snapshot_download("charlesxjyang/benchsignal", repo_type="dataset", revision="v0.1",
                         allow_patterns="data/2026/shard=000*/mentions.parquet")
used = duckdb.sql(f"""
    select distinct work_id, entity_kind, instrument_type, vendor_as_written
    from read_parquet('{path}/data/2026/*/mentions.parquet')
    where entity_kind in ('instrument', 'instrument_accessory')
      and usage_role = 'used_in_this_work' and vendor_as_written is not null
""").df()

# Version 0.1 has names as printed. This adds one standard name per vendor and per instrument class.
names = Taxonomy.from_repo()
used = used.join(used.apply(lambda r: names.values(r.entity_kind, r.instrument_type, r.vendor_as_written),
                            axis=1, result_type="expand"))
print(used.groupby("vendor").work_id.nunique().nlargest(10))
```

Before you compare groups:

- **Count vendors only on items the authors used and that name a vendor**, as above. Authors leave the vendor out for
  59.2% of the items they used.
- **Two language models read the papers.** Claude Haiku 5.5 and GPT-6 Luna agree closely on items that name a vendor, but
  Luna lists more items without one. Check a comparison within each `model`.
- **Accuracy is measured against a stronger model, not against people.** On items that name a vendor, precision is 0.93
  for Haiku and 0.90 for Luna, and recall is 0.86 and 0.90 (Appendix A of the paper).
- **One year of data shows differences between groups, not trends.**

## Repository

| Path | Contents |
|---|---|
| `instrument_dataset/v1/` | The current pipeline: article list, full text, extraction, checks and publishing |
| `instrument_dataset/fulltext/` | Full text from PubMed Central, arXiv and publisher links |
| `instrument_dataset/eval/` | Test set, model comparison, scoring and the spending limit |
| `processing/`, `vendor_mapping_dict.json`, `instrument_mapping_dict.json` | Standard vendor and instrument names |
| `scripts/build_taxonomy.py` | Extends the name dictionaries with new spellings |
| `paper/` | The paper, and the analysis that writes its numbers, tables and figures |

## Rebuild the paper

This needs a LaTeX installation with `latexmk` and access to the dataset. No language model is called.

```bash
python -m paper.analysis.prepare --data data/hf --cache data/paper_cache --download
python -m paper.analysis.build --data data/hf --cache data/paper_cache
cd paper && latexmk -pdf main.tex
```

[`paper/README.md`](paper/README.md) has the details.

## Run the pipeline

The 2026 run is finished. The same commands build another year, with `PIPELINE_RUN_YEAR` set:

```bash
python -m instrument_dataset.v1.run2026 enumerate   # list the articles
python -m instrument_dataset.v1.run2026 run         # download, extract, check and upload, one shard at a time
python -m instrument_dataset.v1.run2026 status
```

**`run` spends money:** 2026 cost about $3,500 in API fees. It needs `PIPELINE_ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` with
`PIPELINE_RUN_CONFIG=luna_med_std`. It submits nothing until you set `PIPELINE_BUDGET_USD`, and stops when that amount is spent.

## Tests

```bash
python -m pytest tests
```

## License

The dataset and the code are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): free to use,
change and share with credit, but not for commercial purposes. The full text is in [`LICENSE`](LICENSE). OpenAlex
metadata is CC0, and each quoted paper keeps its own license.
