---
license: cc-by-nc-4.0
pretty_name: BenchSignal-26
size_categories:
- 10M<n<100M
tags:
- science
- metascience
- scientific-instruments
- openalex
configs:
- config_name: mentions
  default: true
  data_files: data/*/*/mentions.parquet
- config_name: papers
  data_files: data/*/*/papers.parquet
---

# BenchSignal-26

BenchSignal-26 is a dataset of the scientific instruments used in published research: what was used, who made it, and in
which paper. Language models read the full text of open-access articles and list every instrument, with a supporting quote
for each.

- **Code:** [github.com/charlesxjyang/benchsignal](https://github.com/charlesxjyang/benchsignal)
- **Website:** [benchsignal.com](https://benchsignal.com/)
- **License:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

## Contents

Version 0.1 covers articles published from December 1, 2025 to December 1, 2026 and listed in
[OpenAlex](https://openalex.org/), in the physical, life and health sciences. Mathematics, computer science, nursing and
health professions are left out.

| | |
|---|---:|
| Articles in scope | 2.48 million |
| Articles read in full text | 1,786,948 (72.1%) |
| Mentions of instruments, software and facilities | 11.43 million |
| Instruments and accessories the authors used themselves | 5.36 million |

- **`papers`:** one row per article, with its field, journal, countries, institutions and funders.
- **`mentions`:** one row per item in an article, with its type, vendor and model as printed, whether the authors used it
  (`usage_role`), the quote that supports it (`evidence`), and which language model read the paper (`model`). `vendor` and
  `instrument_class` give one standard name to different spellings: "FEI" and "Applied Biosystems" are both Thermo Fisher
  Scientific.

The two join on `work_id`, the article's OpenAlex identifier. The files are in `data/<year>/shard=NNNN/`, by year of
publication, and shard numbers restart in each year. `raw/` has the same tables before duplicates are merged, and `works`,
which also lists the articles whose full text could not be read. The two tables in `taxonomy/` list every
standard name with its spellings and number of mentions.

## Use

```python
import duckdb
from huggingface_hub import snapshot_download

path = snapshot_download("charlesxjyang/benchsignal", repo_type="dataset", revision="v0.1",
                         allow_patterns="data/2026/shard=000*/mentions.parquet")
print(duckdb.sql(f"""
    select vendor, count(distinct work_id) papers
    from read_parquet('{path}/data/2026/*/mentions.parquet')
    where entity_kind in ('instrument', 'instrument_accessory')
      and usage_role = 'used_in_this_work' and vendor is not null
    group by 1 order by 2 desc limit 10
"""))
```

Before you compare groups:

- **Count vendors only on items the authors used and that name a vendor.** Authors leave the vendor out for 59.9% of the
  items they used.
- **Two language models read the papers.** Claude Haiku 5.5 and GPT-6 Luna agree closely on items that name a vendor, but
  Luna lists more items without one. Check a comparison within each `model`. Luna read all of December 2025.
- **Accuracy is measured against a stronger model, not against people.** On items that name a vendor, precision is 0.93
  for Haiku and 0.90 for Luna, and recall is 0.86 and 0.90.

## Version

This is v0.1, the first release. Each release is a tag, so `revision="v0.1"` returns fixed files. On December 28,
2026, the tag was moved to add the articles of December 2025 and the standard names. Before that it was at `f47bc4a`.

## License

The dataset is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): use, change and share it
with credit, but not for commercial purposes. OpenAlex metadata is CC0. Each quoted article keeps its own license, given in
the `license` column of `papers`.
