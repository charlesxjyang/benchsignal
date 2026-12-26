"""Tests for the test-set allocation logic."""

from instrument_dataset.eval.sample import ALLOCATION, FIELD_GROUPS, V0_OVERLAP, YEARS, field_group, refetch_target, year_quotas


def test_refetch_target_reads_source_ids_from_manifest_rows():
    assert refetch_target({"source": "pmc", "source_id": "PMC9456618.1"}) == ("pmc", "PMC9456618")
    assert refetch_target({"source": "arxiv", "source_id": "2212.05594"}) == ("arxiv", "2212.05594")


def test_allocation_totals_300_papers():
    assert sum(ALLOCATION.values()) + V0_OVERLAP == 300


def test_year_quotas_spread_evenly_and_sum_to_n():
    quotas = year_quotas(60, YEARS, seed="g1")
    assert sum(quotas.values()) == 60 and set(quotas) == set(YEARS)
    assert max(quotas.values()) - min(quotas.values()) <= 1
    assert year_quotas(12, YEARS, seed="a") == year_quotas(12, YEARS, seed="a")


def test_excluded_fields_have_no_group():
    assert field_group("https://openalex.org/fields/26") is None  # Mathematics
    assert field_group("https://openalex.org/fields/17") is None  # Computer Science
    assert field_group("https://openalex.org/fields/31") == "physics"
    assert field_group(None) is None


def test_field_groups_do_not_overlap():
    ids = [f for fields in FIELD_GROUPS.values() for f in fields]
    assert len(ids) == len(set(ids))


def test_write_texts_skips_unreadable_supplementary_files(tmp_path):
    import pymupdf

    from instrument_dataset.eval.sample import _write_texts
    from instrument_dataset.fulltext.sources import FullText

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(36, 36, 560, 800), "SEM on a Zeiss Sigma 300. " * 200, fontsize=6)
    paper = FullText(source="pmc", source_id="PMC1.1", main_pdf=doc.tobytes(),
                     supplementary=[("broken.docx", b"PK\x03\x04 not really a zip"), ("ok.pdf", doc.tobytes())])
    written = _write_texts(paper, tmp_path / "W1", keep_pdf=False)
    assert written is not None and written[2] > 0
    assert (tmp_path / "W1" / "si" / "ok.pdf.txt").exists() and not (tmp_path / "W1" / "si" / "broken.docx.txt").exists()
    assert paper.skipped_supplementary == ["broken.docx"] and not (tmp_path / "W1" / "main.pdf").exists()
