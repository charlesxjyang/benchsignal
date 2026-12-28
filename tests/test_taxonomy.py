"""Tests for processing/taxonomy.py: dict-first vendor and instrument mapping applied to mention rows."""

import pytest

from processing.taxonomy import InstrumentMapper, Taxonomy, VendorMapper, fallback_vendor_display


@pytest.fixture
def vendors():
    return VendorMapper({"acme corp": "ACME", "thermo scientific": "Thermo Fisher Scientific"})


@pytest.fixture
def classes():
    return InstrumentMapper({"widget analyzer": "widget analyser (curated)"})


class TestVendorMapper:
    @pytest.mark.parametrize(
        "raw,itype,expected",
        [
            # 2026 owner: brands acquired before 2026 map to their owner
            ("FEI", "transmission electron microscope", "Thermo Fisher Scientific"),
            ("Applied Biosystems", "real-time PCR system", "Thermo Fisher Scientific"),
            ("Invitrogen", None, "Thermo Fisher Scientific"),
            ("Varian", "nmr spectrometer", "Agilent Technologies"),
            ("BioTek", "microplate reader", "Agilent Technologies"),
            ("PANalytical", "x-ray diffractometer", "Malvern Panalytical"),
            # operating companies inside a group keep their own name (no parent roll-up)
            ("AB Sciex", "mass spectrometer", "SCIEX"),
            ("Beckman Coulter Inc.", "centrifuge", "Beckman Coulter"),
            ("TA Instruments", "rheometer", "TA Instruments"),
            ("Molecular Devices", None, "Molecular Devices"),
            # owner depends on the instrument
            ("Philips", "magnetic resonance imaging scanner", "Philips"),
            ("Philips", "transmission electron microscope", "Thermo Fisher Scientific"),
            ("Philips", "x-ray diffractometer", "Malvern Panalytical"),
            ("PerkinElmer", "microplate reader", "Revvity"),
            ("PerkinElmer", "atomic absorption spectrometer", "PerkinElmer"),
            ("Olympus", "confocal microscope", "Evident"),
            ("Olympus", "endoscope", "Olympus"),
            ("GE Healthcare", "computed tomography scanner", "GE HealthCare"),
            ("GE Healthcare", "surface plasmon resonance instrument", "Cytiva"),
            # found while exploring the 21 shards
            ("Leica", "ultramicrotome", "Leica Microsystems"),
            ("Leica", "cryo-ultramicrotome", "Leica Microsystems"),
            ("Leica", "rotary microtome", "Leica Biosystems"),
            ("Reichert-Jung", "ultramicrotome", "Leica Microsystems"),
            ("Reichert", "microtome", "Leica Biosystems"),
            ("Reichert Technologies", "tonometer", "Reichert Technologies"),
            ("Quantachrome Instruments", "gas sorption analyzer", "Anton Paar"),
            ("Xenogen", "in vivo imaging system", "Revvity"),
            ("Caliper Life Sciences", "in vivo imaging system", "Revvity"),
            ("NanoString Technologies", "digital spatial profiler", "Bruker"),
            ("Biacore", "surface plasmon resonance instrument", "Cytiva"),
            ("Amnis", "imaging flow cytometer", "Cytek"),
            ("Bioptigen", "optical coherence tomography system", "Leica Microsystems"),
            ("Molecular Probes", "flow cytometer", "Thermo Fisher Scientific"),
            ("Veeco", "atomic force microscope", "Bruker"),
            ("Veeco", "stylus profilometer", "Bruker"),
            ("Veeco", "atomic layer deposition system", "Veeco"),
            ("Digital Instruments", "atomic force microscope", "Bruker"),
            # operating brands inside a group keep their own name
            ("Andor", "emccd camera", "Andor"),
            ("Luminex", "multiplex analyzer", "Luminex"),
        ],
    )
    def test_rules(self, vendors, raw, itype, expected):
        assert vendors(raw, itype) == expected

    def test_dict_exact_spelling_wins(self, vendors):
        assert vendors("Acme Corp.") == "ACME"

    def test_dict_covers_new_spellings_of_a_known_vendor(self, vendors):
        # not in the dict verbatim, but the same mechanical key as "acme corp"
        assert vendors("ACME Corporation, Boston, USA") == "ACME"

    def test_unknown_vendor_gets_a_clean_display_name(self, vendors):
        assert vendors("Silverson Machines Ltd., Chesham, UK") == "Silverson Machines"

    def test_missing(self, vendors):
        assert vendors(None) is None
        assert vendors("  ") is None


def test_fallback_vendor_display():
    assert fallback_vendor_display("Silverson Machines Ltd.") == "Silverson Machines"
    assert fallback_vendor_display("Becton, Dickinson and Company") == "Becton, Dickinson"
    assert fallback_vendor_display("IKA (Staufen, Germany)") == "IKA"


class TestInstrumentMapper:
    def test_dict_wins(self, classes):
        assert classes("Widget Analyzer") == "widget analyser (curated)"

    def test_rules(self, classes):
        assert classes("nuclear magnetic resonance spectrometer") == "NMR spectrometer"
        assert classes("microplate reader") == "plate reader"

    def test_unknown_type_keeps_its_wording(self, classes):
        assert classes("High shear mixer") == "high shear mixer"
        assert classes("OCT angiography device") == "OCT angiography device"

    def test_missing(self, classes):
        assert classes(None) is None


class TestTaxonomyRow:
    def test_mapped_columns_follow_their_originals(self, vendors, classes):
        tax = Taxonomy(vendors, classes)
        row = {"work_id": "W1", "entity_kind": "instrument", "instrument_type": "nmr spectrometer",
               "technique": "NMR", "vendor_as_written": "Bruker BioSpin", "model_as_written": "Avance III"}
        out = tax.apply(row)
        assert list(out) == ["work_id", "entity_kind", "instrument_type", "instrument_class_id", "instrument_class",
                             "technique", "vendor_as_written", "vendor_id", "vendor", "model_as_written"]
        assert out["vendor"] == "Bruker" and out["vendor_id"] == "bruker"
        assert out["instrument_class"] == "NMR spectrometer" and out["instrument_class_id"] == "nmr-spectrometer"

    def test_software_rows_get_nulls(self, vendors, classes):
        out = Taxonomy(vendors, classes).apply(
            {"entity_kind": "software", "instrument_type": "statistics package", "vendor_as_written": "GraphPad"})
        assert out["vendor"] is None and out["instrument_class"] is None

    def test_missing_vendor_stays_null(self, vendors, classes):
        out = Taxonomy(vendors, classes).apply(
            {"entity_kind": "instrument", "instrument_type": "centrifuge", "vendor_as_written": None})
        assert out["vendor"] is None and out["vendor_id"] is None and out["instrument_class"] == "centrifuge"

    def test_a_name_without_latin_letters_has_no_id(self, vendors, classes):
        out = Taxonomy(vendors, classes).apply({"entity_kind": "instrument", "instrument_type": "显微镜", "vendor_as_written": None})
        assert out["instrument_class"] == "显微镜" and out["instrument_class_id"] is None

    def test_loads_repo_dicts(self):
        tax = Taxonomy.from_repo()
        assert tax.apply({"entity_kind": "instrument", "instrument_type": "sem",
                          "vendor_as_written": "Thermo Scientific"})["vendor"] == "Thermo Fisher Scientific"
