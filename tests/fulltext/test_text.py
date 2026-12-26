"""Tests for turning PDFs/DOCX into text and cutting out the methods sections."""

import io

import docx
import pymupdf

from instrument_dataset.fulltext.text import docx_to_text, methods_excerpt, pdf_to_text


def _pdf(pages):
    doc = pymupdf.open()
    for body in pages:
        page = doc.new_page()
        page.insert_text((72, 72), body)
    return doc.tobytes()


def test_pdf_to_text_returns_text_and_page_count():
    text, n_pages = pdf_to_text(_pdf(["Page one says SEM.", "Page two says XRD."]))
    assert n_pages == 2
    assert "Page one says SEM." in text and "Page two says XRD." in text


def test_pdf_to_text_rejects_non_pdf_bytes():
    assert pdf_to_text(b"<html>captcha</html>") == ("", 0)


def test_docx_to_text_includes_paragraphs_and_tables():
    document = docx.Document()
    document.add_paragraph("Spectra were recorded on a Bruker Avance III.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Instrument"
    table.rows[0].cells[1].text = "Zeiss Sigma 300"
    buffer = io.BytesIO()
    document.save(buffer)
    text = docx_to_text(buffer.getvalue())
    assert "Bruker Avance III" in text and "Zeiss Sigma 300" in text


PAPER = """Title of the paper
Abstract
We studied things.
1. Introduction
Background text that mentions an old Hitachi microscope from prior work.
2. Materials and Methods
2.1. Characterization
XRD patterns were recorded on a Rigaku SmartLab.
3. Results and Discussion
The XRD shows peaks.
4. Conclusions
Done.
References
1. Someone et al.
"""


def test_methods_excerpt_takes_methods_until_results():
    excerpt = methods_excerpt(PAPER)
    assert "Rigaku SmartLab" in excerpt
    assert "Hitachi" not in excerpt and "XRD shows peaks" not in excerpt


def test_methods_excerpt_handles_methods_after_discussion_and_several_sections():
    paper = """Introduction
Intro.
Results
Cells grew.
Discussion
They grew.
Methods
Imaging used a Leica SP8 confocal microscope.
References
Ref.
Supplementary Methods
Flow cytometry on a BD FACSCanto II.
"""
    excerpt = methods_excerpt(paper)
    assert "Leica SP8" in excerpt and "FACSCanto" in excerpt
    assert "Cells grew" not in excerpt and "Ref." not in excerpt


def test_methods_excerpt_recognises_common_headings():
    for heading in ("EXPERIMENTAL SECTION", "Experimental", "II. EXPERIMENTAL DETAILS", "Patients and methods", "STAR★Methods",
                    "Methods and Materials", "Experimental setup", "2 | MATERIALS AND METHODS"):
        paper = f"Introduction\nx\n{heading}\nMeasured with a JEOL JEM-2100F.\nResults\ny\n"
        assert "JEOL" in (methods_excerpt(paper) or ""), heading


def test_methods_excerpt_ignores_heading_words_inside_sentences():
    paper = "Introduction\nThe methods used previously were limited.\nResults\nNothing.\n"
    assert methods_excerpt(paper) is None


def test_methods_excerpt_returns_none_without_methods_heading():
    assert methods_excerpt("Just a letter with no sections.") is None


def _crash(data):
    import os
    os._exit(11)  # stands in for a MuPDF segfault inside the worker


def test_pdf_to_text_survives_a_crashing_parser(monkeypatch):
    from instrument_dataset.fulltext import text
    monkeypatch.setattr(text, "PDF_TIMEOUT_S", 5)
    assert text.pdf_to_text(b"%PDF-1.4 bad", _parse=_crash) == ("", 0)
    # the pool replaces the dead worker, so later PDFs still parse
    assert text.pdf_to_text(_pdf(["Still works."]))[0].strip() == "Still works."
