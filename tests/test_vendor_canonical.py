"""Tests for processing.vendor_canonical (vendor de-duplication)."""

import pytest

from processing.vendor_canonical import (
    canonical_vendor,
    instrument_family,
    parent_company,
    vendor_key,
)


class TestVendorKey:
    @pytest.mark.parametrize(
        "raw",
        [
            "Thermo Fisher Scientific",
            "Thermo Fisher Scientific Inc.",
            "THERMO FISHER SCIENTIFIC",
            "ThermoFisher Scientific",
            "Thermo Fisher Scientific, Waltham, MA, USA",
            "Thermo Fisher Scientific (USA)",
            "Thermo-Fisher Scientific",
        ],
    )
    def test_mechanical_variants_share_a_key(self, raw):
        assert vendor_key(raw) == "thermofisherscientific"

    def test_accents_and_ampersand(self):
        assert vendor_key("bioMérieux") == vendor_key("Biomerieux SA")
        assert vendor_key("Rohde & Schwarz") == "rohdeandschwarz"

    def test_legal_suffix_never_empties_key(self):
        # "AB" is a Swedish legal suffix, but a vendor literally called "AB" must not vanish
        assert vendor_key("AB") == "ab"
        assert vendor_key("Inc.") == "inc"

    def test_becton_dickinson_comma_is_not_a_location_split(self):
        assert vendor_key("Becton, Dickinson and Company") == "bectondickinson"

    def test_none_and_blank(self):
        assert vendor_key(None) == ""
        assert vendor_key("   ") == ""


class TestCanonicalVendor:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Thermo Scientific", "Thermo Fisher Scientific"),
            ("Thermo", "Thermo Fisher Scientific"),
            ("Applied Biosystems", "Thermo Fisher Scientific"),
            ("Invitrogen", "Thermo Fisher Scientific"),
            ("FEI Company", "Thermo Fisher Scientific"),
            ("Thermo Fischer Scientific", "Thermo Fisher Scientific"),
            ("Agilent", "Agilent Technologies"),
            ("BioTek Instruments", "Agilent Technologies"),
            ("Bruker BioSpin", "Bruker"),
            ("Bruker Daltonik GmbH", "Bruker"),
            ("Carl Zeiss Microscopy GmbH", "Zeiss"),
            ("Bio-Rad Laboratories", "Bio-Rad"),
            ("BioRad", "Bio-Rad"),
            ("BD", "BD"),
            ("Becton, Dickinson and Company", "BD"),
            ("Malvern Instruments", "Malvern Panalytical"),
            ("PANalytical", "Malvern Panalytical"),
            ("Perkin Elmer", "PerkinElmer"),
            ("Shimadzu Corporation", "Shimadzu"),
            ("JEOL Ltd.", "JEOL"),
            ("Hitachi High-Technologies Corporation", "Hitachi High-Tech"),
            ("AB Sciex", "SCIEX"),
            # residual typos surfaced by fuzzy matching on the 2026 shards
            ("Schimadzu", "Shimadzu"),
            ("Applied Biosystem", "Thermo Fisher Scientific"),
            ("Termo Fisher", "Thermo Fisher Scientific"),
            ("PerkinElemer", "PerkinElmer"),
            ("Pelkin Elmer", "PerkinElmer"),
            ("Metler Toledo", "Mettler Toledo"),
            ("Quiagen", "Qiagen"),
            ("Anton Parr", "Anton Paar"),
            ("PAN analytical", "Malvern Panalytical"),
            ("Micrometrics", "Micromeritics"),
            ("Beckton Dickinson", "BD"),
            ("Leica Biosystem", "Leica Biosystems"),
            ("Karl Zeiss", "Zeiss"),
            ("10\u00d7 Genomics", "10x Genomics"),
        ],
    )
    def test_aliases(self, raw, expected):
        assert canonical_vendor(raw) == expected

    def test_philips_depends_on_instrument(self):
        assert canonical_vendor("Philips", "magnetic resonance imaging scanner") == "Philips"
        assert canonical_vendor("Philips", "transmission electron microscope") == "Thermo Fisher Scientific"
        assert canonical_vendor("Philips", "x-ray diffractometer") == "Malvern Panalytical"

    def test_varian_depends_on_instrument(self):
        assert canonical_vendor("Varian", "nuclear magnetic resonance spectrometer") == "Agilent Technologies"
        assert canonical_vendor("Varian", "linear accelerator") == "Varian Medical Systems"

    def test_ge_depends_on_instrument(self):
        assert canonical_vendor("GE Healthcare", "computed tomography scanner") == "GE HealthCare"
        assert canonical_vendor("GE Healthcare", "surface plasmon resonance instrument") == "Cytiva"

    def test_siemens_depends_on_instrument(self):
        assert canonical_vendor("Siemens", "mri scanner") == "Siemens Healthineers"
        assert canonical_vendor("Siemens", "x-ray diffractometer") == "Bruker"

    def test_lookalike_vendors_stay_separate(self):
        assert canonical_vendor("TESCAN") != canonical_vendor("Tecan")
        assert canonical_vendor("ADInstruments") != canonical_vendor("TA Instruments")
        assert canonical_vendor("SIGLENT Technologies") != canonical_vendor("Agilent Technologies")

    def test_unknown_vendor_falls_back_to_key(self):
        assert canonical_vendor("Some Tiny Startup GmbH") == "sometinystartup"

    def test_missing_vendor(self):
        assert canonical_vendor(None) is None
        assert canonical_vendor("") is None


class TestParentCompany:
    def test_rollups(self):
        assert parent_company("SCIEX") == "Danaher"
        assert parent_company("Beckman Coulter") == "Danaher"
        assert parent_company("TA Instruments") == "Waters"
        assert parent_company("Bruker") == "Bruker"


class TestInstrumentFamily:
    @pytest.mark.parametrize(
        "itype,expected",
        [
            ("nuclear magnetic resonance spectrometer", "NMR spectrometer"),
            ("NMR spectrometer", "NMR spectrometer"),
            ("solid-state nmr spectrometer", "NMR spectrometer"),
            ("low-field nuclear magnetic resonance analyzer", "TD/low-field NMR"),
            ("magnetic resonance imaging scanner", None),
            ("transmission electron microscope", "TEM"),
            ("high-resolution transmission electron microscope", "TEM"),
            ("scanning transmission electron microscope", "STEM"),
            ("aberration-corrected scanning transmission electron microscope", "STEM"),
            ("cryo-electron microscope", "cryo-EM"),
            ("cryo-transmission electron microscope", "cryo-EM"),
            ("scanning electron microscope", "SEM"),
            ("field emission scanning electron microscope", "SEM"),
            ("electron microscope", None),
        ],
    )
    def test_families(self, itype, expected):
        assert instrument_family(itype) == expected
