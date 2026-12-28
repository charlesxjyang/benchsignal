# BenchSignal

BenchSignal-26 is a dataset of the scientific instruments used in published research: what was used, who made it, and in
which paper. Language models read the full text of open-access articles and list every instrument, with a supporting
quote for each.

This repository holds the code that builds the dataset, the mapping of vendor and instrument names, and the analysis for a
paper in preparation.

- **Dataset:** [huggingface.co/datasets/charlesxjyang/benchsignal](https://huggingface.co/datasets/charlesxjyang/benchsignal)
- **Website:** [benchsignal.com](https://benchsignal.com/)

## What is in v0.2

Version 0.2 covers articles published from December 1, 2025 to December 1, 2026 and listed in
[OpenAlex](https://openalex.org/), in the physical, life and health sciences. Mathematics, computer science, nursing and
health professions are left out. Version 0.1 had the articles of 2026 only.

| | |
|---|---:|
| Articles in scope | 2.48 million |
| Articles read in full text | 1,786,948 (72.1%) |
| Mentions of instruments, software and facilities | 11.43 million |
| Instruments and accessories the authors used themselves | 5.36 million |

`data/<year>/` has two tables, joined by `work_id`:

- **`papers`:** one row per article, with its field, journal, countries, institutions and funders.
- **`mentions`:** one row per item in an article, with its type, vendor and model as printed, whether the authors used it
  (`usage_role`), the quote that supports it (`evidence`), and which language model read the paper (`model`).

`raw/<year>/` has the tables before duplicates are merged, including articles whose full text could not be read. All
columns are described in
[`DATASET_SCHEMA.md`](instrument_dataset/v1/DATASET_SCHEMA.md).

## Use the data

```bash
pip install -r requirements.txt
```

Run this from the root of the repository. It counts
papers per vendor in the first ten of 136 shards:

```python
import duckdb
from huggingface_hub import snapshot_download
from processing.taxonomy import Taxonomy

path = snapshot_download("charlesxjyang/benchsignal", repo_type="dataset", revision="v0.2",
                         allow_patterns="data/2026/shard=000*/mentions.parquet")
used = duckdb.sql(f"""
    select distinct work_id, entity_kind, instrument_type, vendor_as_written
    from read_parquet('{path}/data/2026/*/mentions.parquet')
    where entity_kind in ('instrument', 'instrument_accessory')
      and usage_role = 'used_in_this_work' and vendor_as_written is not null
""").df()

# The tables have names as printed. This adds one standard name per vendor and per instrument class.
names = Taxonomy.from_repo()
used = used.join(used.apply(lambda r: names.values(r.entity_kind, r.instrument_type, r.vendor_as_written),
                            axis=1, result_type="expand"))
print(used.groupby("vendor").work_id.nunique().nlargest(10))
```

Before you compare groups:

- **Count vendors only on items the authors used and that name a vendor**, as above. Authors leave the vendor out for
  59.9% of the items they used.
- **Two language models read the papers.** Claude Haiku 5.5 and GPT-6 Luna agree closely on items that name a vendor, but
  Luna lists more items without one. Check a comparison within each `model`.
- **Accuracy is measured against a stronger model, not against people.** On items that name a vendor, precision is 0.93
  for Haiku and 0.90 for Luna, and recall is 0.86 and 0.90.
- **One year of data shows differences between groups, not trends.**

## Repository

| Path | Contents |
|---|---|
| `instrument_dataset/v1/` | The current pipeline: article list, full text, extraction, checks and publishing |
| `instrument_dataset/fulltext/` | Full text from PubMed Central, arXiv and publisher links |
| `instrument_dataset/eval/` | Test set, model comparison, scoring and the spending limit |
| `processing/`, `vendor_mapping_dict.json`, `instrument_mapping_dict.json` | Standard vendor and instrument names |
| `scripts/build_taxonomy.py` | Extends the name dictionaries with new spellings |
| `paper/analysis/` | The paper's analysis: numbers, tables and figures |

## Reproduce the analysis

This downloads the dataset and computes every number, table and figure in the paper. No language model is called.

```bash
python -m paper.analysis.prepare --data data/hf --cache data/paper_cache --download
python -m paper.analysis.build --data data/hf --cache data/paper_cache
```

[`paper/README.md`](paper/README.md) has the details.

## Recreate the dataset

The code covers every step: listing articles, downloading full text, extraction, checks, merging and publishing. You supply
your own keys as environment variables. This repository contains none.

| Variable | Needed for |
|---|---|
| `OPENALEX_API_KEY` | Listing articles (free) |
| `PIPELINE_ANTHROPIC_API_KEY` | Extraction with Claude Haiku 5.5, the default |
| `OPENAI_API_KEY` | Extraction with GPT-6 Luna, when `PIPELINE_RUN_CONFIG=luna_med_std` |
| `PIPELINE_BUDGET_USD` | The most you allow the pipeline to spend. The default is 0, so nothing is submitted until you set it |

```bash
python -m instrument_dataset.v1.run2026 enumerate   # list the articles
python -m instrument_dataset.v1.run2026 run         # download, extract and check, one shard at a time
python -m instrument_dataset.v1.run2026 status
```

**`run` spends money:** the dataset cost about $3,500 in API fees. It stops when the budget is spent and can be restarted. Results stay
on your machine unless you add `--hf-repo <user>/<name>`, which uploads them to a private Hugging Face dataset (log in first
with `hf auth login`). Set `PIPELINE_RUN_YEAR` to build another year, and `PIPELINE_RUN_MONTHS` to
limit it to some months.

The articles of 2026 were read in three passes. Haiku read shards 0 to 67 and Luna the rest. `run2026 topup` then added
articles that OpenAlex had indexed late, and `instrument_dataset/v1/refusals.py` gave Luna the papers that Haiku had refused.
The articles of December 2025 were a separate run on Luna (`PIPELINE_RUN_YEAR=2025 PIPELINE_RUN_MONTHS=12
PIPELINE_RUN_SHARDS=13`), which `instrument_dataset/v1/release.py` added to the dataset.

A new run will be close to the released data but not identical: OpenAlex and publishers' sites change, and language models do not
answer the same way twice. The exact list of articles is in the dataset's `raw/` tables.

## Tests

```bash
python -m pytest tests
```

## License

The dataset and the code are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): free to use,
change and share with credit, but not for commercial purposes. The full text is in [`LICENSE`](LICENSE). OpenAlex
metadata is CC0, and each quoted paper keeps its own license.
