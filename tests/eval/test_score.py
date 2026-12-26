"""Tests for scoring candidate extractions against reference annotations."""

from instrument_dataset.eval.score import Totals, profile, score_paper, v0_to_v1_mentions


def test_profile_summarizes_tokens_cost_and_mentions_per_paper():
    rows = [
        {"output": {"mentions": [{"entity_kind": "instrument", "usage_role": "used_in_this_work", "vendor_as_written": "Zeiss"},
                                 {"entity_kind": "software", "usage_role": "used_in_this_work", "vendor_as_written": None}]},
         "usage": {"input_tokens": 20_000, "output_tokens": 2_000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}},
        {"output": None, "usage": {"input_tokens": 10_000, "output_tokens": 1_000}},
    ]
    p = profile(rows, "claude-haiku-5-5")
    assert p["papers"] == 2 and p["parsed"] == 1
    assert p["mentions_per_paper"] == 2.0 and p["used_instruments_per_paper"] == 1.0 and p["used_instrument_vendor_share"] == 1.0
    assert p["mean_input_tokens"] == 15_000 and p["mean_output_tokens"] == 1_500
    assert abs(p["batch_cost_per_paper"] - (30_000 * 0.05 + 3_000 * 0.25) / 1e6 / 2) < 1e-12

TEXT = ("2. Methods. Products were characterized by NMR, MS and HPLC. "
        "Morphology was imaged with a scanning electron microscope (Zeiss Sigma 300, Oberkochen, Germany). "
        "Images were analysed in ImageJ. XRD patterns were recorded on a Rigaku SmartLab.")


def m(kind="instrument", role="used_in_this_work", type_="", vendor=None, model=None, evidence=""):
    return {"entity_kind": kind, "usage_role": role, "instrument_type": type_, "technique": None, "vendor_as_written": vendor,
            "model_as_written": model, "facility_as_written": None, "vendor_location_as_written": None,
            "evidence": evidence, "location_in_paper": "methods"}


REFERENCE = [
    m(type_="nmr spectrometer", evidence="characterized by NMR, MS and HPLC"),
    m(type_="mass spectrometer", evidence="characterized by NMR, MS and HPLC"),
    m(type_="hplc system", evidence="characterized by NMR, MS and HPLC"),
    m(type_="scanning electron microscope", vendor="Zeiss", model="Sigma 300",
      evidence="imaged with a scanning electron microscope (Zeiss Sigma 300, Oberkochen, Germany)"),
    m(type_="x-ray diffractometer", vendor="Rigaku", model="SmartLab", evidence="XRD patterns were recorded on a Rigaku SmartLab"),
    m(kind="software", type_="image analysis software", model="ImageJ", evidence="Images were analysed in ImageJ"),
]


def test_identical_extraction_scores_perfectly():
    t = score_paper(REFERENCE, REFERENCE, TEXT)
    assert (t.tp, t.fp, t.fn) == (5, 0, 0)  # software is not scored as an instrument
    assert t.vendor_correct == 2 and t.vendor_in_reference == 2 and t.vendor_hallucinated == 0


def test_abbreviated_types_and_partial_lists_match_correctly():
    candidate = [
        m(type_="NMR", evidence="characterized by NMR, MS and HPLC"),
        m(type_="HPLC", evidence="characterized by NMR, MS and HPLC"),
        m(type_="SEM", vendor="Zeiss", model="Sigma 300", evidence="scanning electron microscope (Zeiss Sigma 300"),
    ]
    t = score_paper(candidate, REFERENCE, TEXT)
    assert (t.tp, t.fp, t.fn) == (3, 0, 2)  # NMR must not be paired with the MS reference
    assert t.vendor_correct == 1


def test_wrong_and_invented_vendors_are_counted():
    candidate = [
        m(type_="scanning electron microscope", vendor="JEOL", evidence="imaged with a scanning electron microscope"),
        m(type_="nmr spectrometer", vendor="Bruker", evidence="characterized by NMR, MS and HPLC"),
    ]
    t = score_paper(candidate, REFERENCE, TEXT)
    assert t.tp == 2 and t.vendor_correct == 0 and t.vendor_hallucinated == 1


def test_unverifiable_evidence_and_wrong_role_are_tracked():
    candidate = [
        m(type_="atomic force microscope", evidence="AFM images were taken on a Bruker Icon"),
        m(type_="x-ray diffractometer", role="referenced_from_other_work", vendor="Rigaku", evidence="XRD patterns were recorded on a Rigaku SmartLab"),
    ]
    t = score_paper(candidate, REFERENCE, TEXT)
    assert t.fp == 1 and t.evidence_unverified == 1
    assert t.fn == 5  # the XRD entry has the wrong usage role, so it does not count as a found instrument


def test_totals_add_up_and_report_rates():
    total = Totals()
    total.add(score_paper(REFERENCE, REFERENCE, TEXT))
    total.add(score_paper([], REFERENCE, TEXT))
    summary = total.summary()
    assert summary["precision"] == 1.0 and summary["recall"] == 0.5 and summary["papers"] == 2


def test_v0_mentions_convert_with_unknown_as_null_and_copies_dropped():
    rows = [{"instrument_type": "Mass Spectrometer", "vendor": "Unknown", "model_or_series": "Unknown", "evidence": "e", "is_fewshot_row": False},
            {"instrument_type": "HPLC System", "vendor": "Unknown", "model_or_series": "Unknown", "evidence": "HPLC (UV)", "is_fewshot_row": True}]
    converted = v0_to_v1_mentions(rows)
    assert len(converted) == 1 and converted[0]["vendor_as_written"] is None and converted[0]["entity_kind"] == "instrument"
