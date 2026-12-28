# BenchSignal-26 v0.1: tables and columns

## Scope

- OpenAlex works of type `article`, published from December 1, 2025 to December 1, 2026, with a PDF link.
- Primary topic in the Physical, Life or Health Sciences, without Mathematics, Computer Science, Nursing and Health
  Professions.

## Files

Parquet files in 123 parts, or shards:

| Path | Contents |
|---|---|
| `data/<year>/shard=NNNN/papers.parquet` | One row per article whose full text was obtained |
| `data/<year>/shard=NNNN/mentions.parquet` | One row per item in an article, with duplicates within an article merged |
| `raw/<year>/shard=NNNN/works.parquet` | One row per article listed, with or without full text. Use it as the denominator |
| `raw/<year>/shard=NNNN/papers.parquet`, `mentions.parquet` | Extraction results before merging |

`raw/` shards 0 to 9 still contain Nursing and Health Professions articles. `data/` does not.

## `papers`

| Column | Meaning |
|---|---|
| `work_id`, `doi`, `title`, `language` | Identifiers and basic metadata from OpenAlex |
| `publication_year`, `publication_date`, `type` | Publication date and OpenAlex type |
| `journal_id`, `journal_name`, `publisher`, `oa_status` | Venue and open-access status |
| `domain`, `field`, `subfield`, `topic`, `topic_id`, `keywords` | OpenAlex primary topic and keywords |
| `field_group` | Coarser grouping of fields used in the pipeline |
| `countries`, `first_author_country`, `institution_ids`, `n_authors` | Affiliations. There are no author names |
| `funder_ids`, `funder_names` | Funders |
| `source`, `source_id`, `license` | Where the full text came from (`pmc`, `arxiv` or `url`), and the license of that copy |
| `status` | `ok`, or why the extraction failed: `refusal`, `max_tokens`, `errored` |
| `document_type` | The model's reading: `original_research`, `review`, `case_report`, `methods_or_protocol`, `other` |
| `n_mentions`, `n_used_instruments` | Counts after merging. The second counts instruments and accessories the authors used |
| `model`, `extraction_version` | Which language model read the paper, and with which settings and prompt |
| `input_tokens`, `output_tokens`, `batch_cost_usd` | Tokens and API cost |

## `mentions`

| Column | Meaning |
|---|---|
| `work_id` | Joins to `papers` |
| `mention_index`, `merged_mention_indexes` | Position in the article's list, and the raw mentions merged into this row |
| `entity_kind` | `instrument`, `instrument_accessory`, `software`, `consumable_or_kit`, `facility_or_service` |
| `usage_role` | `used_in_this_work`, `referenced_from_other_work`, `subject_of_study`, `simulated_or_designed` |
| `instrument_type`, `technique` | Generic type in English, and the technique as named |
| `vendor_as_written`, `model_as_written` | As printed. Empty if the article does not state them |
| `vendor_id`, `vendor`, `instrument_class_id`, `instrument_class` | Standard names, described below |
| `vendor_location_as_written`, `facility_as_written` | As printed, for example "Chesham, UK" |
| `evidence`, `location_in_paper` | Verbatim quote, and the part of the article it comes from |
| `evidence_verified`, `evidence_score` | Whether the quote was found in the text, and the match score |
| `model`, `extraction_version` | Which language model read the paper, and with which settings and prompt |

`extraction_version` names the extraction setup, not the dataset version.

## `works`

The OpenAlex columns of `papers`, plus `acquired`, `acquired_from` and `acquisition_error`, for example `http_403`,
`robots_disallowed` or `not_a_pdf`.

## Standard names

`vendor` and `instrument_class` in `mentions` give one name to different spellings. The `raw/` tables have names as printed only.
`processing/taxonomy.py` does the mapping, and `instrument_dataset/v1/names.py` adds the columns.

- `vendor` is the company that sold the brand in 2026: FEI, Applied Biosystems and Invitrogen become Thermo Fisher
  Scientific. It stops at the operating company, so SCIEX and Beckman Coulter keep their own names.
- Some names depend on the instrument, such as Philips for MRI scanners and for electron microscopes.
- The dictionaries `vendor_mapping_dict.json` and `instrument_mapping_dict.json` can be edited by hand. They take
  priority over the rules in the code.
- Rare names stay as printed, with legal suffixes and addresses removed. Names that differ only in case or punctuation can have
  different `vendor` values but share a `vendor_id`.
- Software has no standard names, and neither do vendors printed only in a non-Latin script (0.5% of the used items that name a
  vendor).
- `taxonomy/vendors.parquet` and `taxonomy/instrument_classes.parquet` list every standard name with its spellings, most common
  first, and its number of mentions. A spelling can belong to two vendors, so use the columns rather than this list to map names.

## License

Annotations are licensed under CC BY-NC 4.0. OpenAlex metadata is CC0. Evidence quotes are short excerpts, and each source
article keeps its own license.
