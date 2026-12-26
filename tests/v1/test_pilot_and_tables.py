"""Tests for v1 pilot sampling helpers, batch chunking, and building v1 tables from results."""

import json

from instrument_dataset.eval.run_batch import chunk_requests
from instrument_dataset.fulltext.web import host_of, looks_like_pdf
from instrument_dataset.v1.pilot import fetch_plan
from instrument_dataset.v1.tables import build_tables


def test_fetch_plan_orders_pmc_arxiv_then_pdf_links_without_duplicates():
    work = {
        "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/123"},
        "best_oa_location": {"pdf_url": "https://repo.example/a.pdf"},
        "primary_location": {"pdf_url": "https://publisher.example/a.pdf"},
        "locations": [{"landing_page_url": "https://arxiv.org/abs/2601.00001", "pdf_url": "https://arxiv.org/pdf/2601.00001"},
                      {"pdf_url": "https://publisher.example/a.pdf"}, {"pdf_url": "https://mirror.example/a.pdf"}],
    }
    assert fetch_plan(work) == [("pmc", "PMC123"), ("arxiv", "2601.00001"), ("url", "https://repo.example/a.pdf"),
                                ("url", "https://publisher.example/a.pdf"), ("url", "https://mirror.example/a.pdf")]
    assert fetch_plan({"ids": {}, "locations": []}) == []


def test_web_helpers():
    assert host_of("https://www.Nature.com/articles/x.pdf") == "www.nature.com"
    assert looks_like_pdf(b"%PDF-1.7 ...") and looks_like_pdf(b"\n %PDF-1.4") and not looks_like_pdf(b"<!DOCTYPE html>")


def test_chunk_requests_respects_size_and_count_limits():
    requests = [{"custom_id": str(i), "params": {"messages": [{"role": "user", "content": "x" * 1000}]}} for i in range(10)]
    chunks = chunk_requests(requests, max_bytes=3500, max_requests=100)
    assert [len(c) for c in chunks] == [3, 3, 3, 1]
    assert [len(c) for c in chunk_requests(requests, max_bytes=10**9, max_requests=4)] == [4, 4, 2]
    assert sum(chunk_requests(requests, max_bytes=10**9, max_requests=100), []) == requests


def _mention(evidence, vendor="Zeiss"):
    return {"entity_kind": "instrument", "usage_role": "used_in_this_work", "instrument_type": "scanning electron microscope",
            "technique": None, "vendor_as_written": vendor, "model_as_written": "Sigma 300", "facility_as_written": None,
            "vendor_location_as_written": None, "evidence": evidence, "location_in_paper": "methods"}


def test_build_tables_verifies_evidence_and_keeps_failures(tmp_path):
    papers = tmp_path / "papers"
    for key, text in {"W1": "SEM images were taken on a Zeiss Sigma 300 microscope.", "W2": "Nothing here."}.items():
        (papers / key / "si").mkdir(parents=True)
        (papers / key / "main.txt").write_text(text)
    manifest = [{"key": "W1", "work_id": "https://openalex.org/W1", "year": "2026", "field_group": "physics", "source": "pmc",
                 "source_id": "PMC1.1", "license": "CC BY"},
                {"key": "W2", "work_id": "https://openalex.org/W2", "year": "2026", "field_group": "physics", "source": "pmc",
                 "source_id": "PMC2.1", "license": "CC BY"}]
    results = {
        "W1": {"key": "W1", "status": "succeeded", "stop_reason": "end_turn", "model": "claude-haiku-5-5",
               "usage": {"input_tokens": 100, "output_tokens": 50},
               "output": {"document_type": "original_research", "mentions": [_mention("SEM images were taken on a Zeiss Sigma 300"),
                                                                              _mention("made-up sentence", vendor=None)]}},
        "W2": {"key": "W2", "status": "succeeded", "stop_reason": "refusal", "model": "claude-haiku-5-5",
               "usage": {"input_tokens": 80, "output_tokens": 0}, "output": None},
    }
    paper_rows, mention_rows = build_tables(manifest, results, papers, prompt_version="abc", config="haiku_med_full")
    by_key = {r["work_id"]: r for r in paper_rows}
    assert by_key["https://openalex.org/W1"]["status"] == "ok" and by_key["https://openalex.org/W1"]["n_mentions"] == 2
    assert by_key["https://openalex.org/W2"]["status"] == "refusal" and by_key["https://openalex.org/W2"]["n_mentions"] == 0
    assert [m["evidence_verified"] for m in mention_rows] == [True, False]
    assert all(m["extraction_version"] == "v1:haiku_med_full:abc" for m in mention_rows)
    assert by_key["https://openalex.org/W1"]["batch_cost_usd"] > 0
    # taxonomy step: mapped columns sit right after the extracted ones
    first = mention_rows[0]
    keys = list(first)
    assert keys[keys.index("instrument_type") + 1: keys.index("instrument_type") + 3] == ["instrument_class_id", "instrument_class"]
    assert keys[keys.index("vendor_as_written") + 1: keys.index("vendor_as_written") + 3] == ["vendor_id", "vendor"]
    assert (first["vendor"], first["vendor_id"]) == ("Zeiss", "zeiss")
    assert first["instrument_class"] == "scanning electron microscope"
    assert mention_rows[1]["vendor"] is None and mention_rows[1]["vendor_id"] is None


def test_slim_keeps_the_openalex_metadata_for_the_works_table():
    from instrument_dataset.v1.pilot import _slim

    work = {
        "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/x", "title": "T", "publication_year": 2026,
        "publication_date": "2026-03-04", "type": "article", "language": "en", "open_access": {"oa_status": "gold"},
        "primary_location": {"source": {"id": "https://openalex.org/S1", "display_name": "J Chem", "host_organization_name": "Pub"}},
        "primary_topic": {"id": "https://openalex.org/T1", "display_name": "Topic", "subfield": {"display_name": "Sub"},
                          "field": {"display_name": "Chemistry"}, "domain": {"display_name": "Physical Sciences"}},
        "keywords": [{"display_name": "catalysis"}, {"display_name": "zeolites"}],
        "authorships": [{"author_position": "first", "institutions": [{"id": "https://openalex.org/I1", "country_code": "DE"}]},
                        {"author_position": "last", "institutions": [{"id": "https://openalex.org/I2", "country_code": "US"}]}],
        "funders": [{"id": "https://openalex.org/F1", "display_name": "NSF"}],
    }
    slim = _slim(work)
    assert (slim["journal_name"], slim["publisher"], slim["publication_date"]) == ("J Chem", "Pub", "2026-03-04")
    assert slim["countries"] == ["DE", "US"] and slim["first_author_country"] == "DE" and slim["n_authors"] == 2
    assert slim["keywords"] == ["catalysis", "zeolites"] and slim["funder_names"] == ["NSF"] and slim["topic"] == "Topic"


def test_openalex_url_redaction_hides_the_api_key():
    from instrument_dataset.eval.sample import _openalex_url, redact

    url = _openalex_url({"filter": "x"}, api_key="secret123")
    assert "api_key=secret123" in url and "secret123" not in redact(url)
