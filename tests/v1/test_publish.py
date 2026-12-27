from instrument_dataset.v1.publish import _defines, _is_abbreviation, merge_paper_mentions, publish_tables


def m(i, vendor=None, model=None, itype="spectrometer", kind="instrument", role="used_in_this_work", **extra):
    return {"work_id": "W1", "mention_index": i, "entity_kind": kind, "usage_role": role, "instrument_type": itype,
            "technique": None, "vendor_as_written": vendor, "model_as_written": model, "facility_as_written": None,
            "vendor_location_as_written": extra.get("loc"), "evidence": extra.get("evidence", f"e{i}"), "location_in_paper": "methods",
            "evidence_verified": True, "evidence_score": 100.0, "extraction_version": "v"}


def test_same_vendor_and_model_after_normalising_merge():
    out = merge_paper_mentions([m(0, "Bruker", "Avance III 400"), m(1, "bruker", "AVANCE-III 400", loc="Germany")], "claude-haiku-5-5")
    assert len(out) == 1
    assert out[0]["merged_mention_indexes"] == [0, 1]
    assert out[0]["vendor_location_as_written"] == "Germany"  # the more complete row wins
    assert out[0]["model"] == "claude-haiku-5-5"


def test_different_models_stay_separate():
    out = merge_paper_mentions([m(0, "Bruker", "Avance 400"), m(1, "Bruker", "Avance 600")])
    assert len(out) == 2


def test_vendorless_mention_of_named_model_merges():
    out = merge_paper_mentions([m(0, "Thermo Fisher", "Orbitrap Exploris 480"), m(1, None, "Orbitrap Exploris 480")])
    assert [r["merged_mention_indexes"] for r in out] == [[0, 1]]
    assert out[0]["vendor_as_written"] == "Thermo Fisher"


def test_abbreviation_merges_into_unique_full_name_of_same_type():
    rows = [m(0, "Abbott", "Freestyle Libre Pro 2", itype="continuous glucose monitor",
              evidence="using the Freestyle Libre Pro 2 (FSLP; Abbott) and the FreeStyle Libre IQ (FSL IQ)"),
            m(1, None, "FSLP", itype="continuous glucose monitor"),
            m(2, None, "FSL IQ", itype="continuous glucose monitor")]
    out = merge_paper_mentions(rows)
    assert [r["merged_mention_indexes"] for r in out] == [[0, 1], [2]]  # FSL IQ is defined, but for another device


def test_abbreviation_not_defined_in_brackets_stays_separate():
    rows = [m(0, None, "CIRCOS", kind="software", evidence="plots were drawn with CCS and CIRCOS"), m(1, None, "CCS", kind="software")]
    assert len(merge_paper_mentions(rows)) == 2


def test_abbreviation_with_two_candidates_is_left_alone():
    rows = [m(0, "Agilent", "Mass Spectrometer 1 (MS)"), m(1, "Waters", "Mass Spec 2 (MS)"), m(2, None, "MS")]
    assert len(merge_paper_mentions(rows)) == 3


def test_kinds_never_merge_and_strongest_role_wins():
    rows = [m(0, "Leica", "SP8", role="referenced_from_other_work"), m(1, "Leica", "SP8"),
            m(2, "Leica", "SP8", kind="software")]
    out = merge_paper_mentions(rows)
    assert [r["merged_mention_indexes"] for r in out] == [[0, 1], [2]]
    assert out[0]["usage_role"] == "used_in_this_work"


def test_vendor_and_type_merge_but_rows_without_vendor_and_model_do_not():
    rows = [m(0, "BD", None, itype="flow cytometer"), m(1, "BD", None, itype="Flow cytometer"),
            m(2, None, None, itype="laser"), m(3, None, None, itype="laser")]
    assert [r["merged_mention_indexes"] for r in merge_paper_mentions(rows)] == [[0, 1], [2], [3]]


def test_non_latin_names_are_compared_not_erased():
    rows = [m(0, "Витал Девелопмент", None, itype="reagent kit"), m(1, "Эко-сервис", None, itype="reagent kit"),
            m(2, None, "Біонорма Азот"), m(3, None, "Біонорма Фосфор"), m(4, None, "біонорма азот")]
    assert [r["merged_mention_indexes"] for r in merge_paper_mentions(rows)] == [[0], [1], [2, 4], [3]]


def test_abbreviation_helpers():
    assert _is_abbreviation("FSLP") and not _is_abbreviation("Orbitrap") and not _is_abbreviation("Avance III")
    assert _defines("FSLP", {"model_as_written": "Freestyle Libre Pro 2", "evidence": "the Freestyle Libre Pro 2 (FSLP)"})
    assert _defines("MTAG", {"model_as_written": "Multi-Trait Analysis of GWAS (MTAG)", "evidence": ""})
    assert not _defines("FSLIQ", {"model_as_written": "Freestyle Libre Pro 2",
                                   "evidence": "the Freestyle Libre Pro 2 (FSLP) and the FreeStyle Libre IQ (FSLIQ)"})
    assert not _defines("MAGMA", {"model_as_written": "Multi-Trait Analysis of GWAS (MTAG)", "evidence": "MAGMA and MTAG"})


def test_publish_tables_drops_works_without_full_text_and_recounts():
    works = [{"work_id": "W1", "title": "t", "publication_year": 2026, "acquired": True, "acquired_from": "pmc", "acquisition_error": None},
             {"work_id": "W2", "title": "u", "publication_year": 2026, "acquired": False, "acquired_from": None, "acquisition_error": "http_403"}]
    papers = [{"work_id": "W1", "key": "k1", "year": 2026, "status": "ok", "model": "gpt-6-luna", "n_mentions": 2, "n_used_instruments": 2}]
    mentions = [m(0, "Bruker", "Avance 400"), m(1, "Bruker", "Avance 400")]
    pub_papers, pub_mentions = publish_tables(works, papers, mentions)
    assert [p["work_id"] for p in pub_papers] == ["W1"]
    assert pub_papers[0]["n_mentions"] == 1 and pub_papers[0]["n_used_instruments"] == 1
    assert "key" not in pub_papers[0] and "acquired" not in pub_papers[0] and pub_papers[0]["title"] == "t"
    assert pub_mentions[0]["model"] == "gpt-6-luna"


def test_publish_tables_drops_excluded_fields_and_their_mentions():
    works = [{"work_id": "W1", "field": "Chemistry", "acquired": True}, {"work_id": "W2", "field": "Nursing", "acquired": True}]
    papers = [{"work_id": "W1", "model": "m"}, {"work_id": "W2", "model": "m"}]
    mentions = [m(0, "Bruker", "Avance 400"), {**m(0, "Philips", "Ingenia"), "work_id": "W2"}]
    pub_papers, pub_mentions = publish_tables(works, papers, mentions)
    assert [p["work_id"] for p in pub_papers] == ["W1"] and {x["work_id"] for x in pub_mentions} == {"W1"}


def test_standard_names_follow_the_merged_row():
    """A merged row can take its vendor from a duplicate; the standard names must match the merged wording."""
    raw = [m(0, None, "Avance III 400", itype="NMR spectrometer", loc="Germany", evidence="Avance III 400 (Germany)"),
           m(1, "Bruker BioSpin", "Avance III 400", itype="NMR spectrometer")]
    raw[0].update(vendor_id=None, vendor=None)  # as extracted: this mention names no vendor
    works = [{"work_id": "W1", "acquired": True, "field": "Chemistry"}]
    _, mentions = publish_tables(works, [{"work_id": "W1", "model": "x"}], raw)
    assert len(mentions) == 1
    row = mentions[0]
    assert row["vendor_as_written"] == "Bruker BioSpin"
    assert (row["vendor"], row["vendor_id"]) == ("Bruker", "bruker")
    assert row["instrument_class"] == "NMR spectrometer"


def test_every_published_mention_has_the_standard_name_columns():
    """Shards extracted before the mapping existed get the columns too, so all shards share one layout."""
    works = [{"work_id": "W1", "acquired": True, "field": "Chemistry"}]
    raw = [m(0, "FEI", "Talos F200X", itype="TEM"), m(1, "Fiji", "ImageJ", kind="software")]
    _, mentions = publish_tables(works, [{"work_id": "W1", "model": "x"}], raw)
    assert len({tuple(r) for r in mentions}) == 1  # same columns, same order
    assert mentions[0]["vendor"] == "Thermo Fisher Scientific"


def test_repo_id_points_auto_at_the_published_dataset():
    from types import SimpleNamespace

    from instrument_dataset.v1.publish import dataset_id

    api = SimpleNamespace(whoami=lambda: {"name": "someone"})
    assert dataset_id(api, "auto") == "someone/benchsignal"
    assert dataset_id(api, "other/name") == "other/name"
