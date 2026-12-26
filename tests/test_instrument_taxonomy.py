"""Tests for instrument classes (processing/instrument_taxonomy.py)."""

import pytest

from processing.instrument_taxonomy import instrument_class, instrument_class_key, slug


class TestInstrumentClassKey:
    @pytest.mark.parametrize(
        "a,b",
        [
            ("real-time PCR system", "real-time pcr system"),
            ("high-performance liquid chromatograph", "high performance liquid chromatograph"),
            ("stereo microscope", "stereomicroscope"),
            ("flow cytometry system", "flow cytometer"),
            ("thermogravimetric analyser", "thermogravimetric analyzer"),
            ("X-ray diffractometer", "x ray diffractometer"),
            ("UV-Vis spectrophotometer", "uv/vis spectrophotometer"),
            ("UV-Vis spectrophotometer", "UV-visible spectrophotometer"),
            ("confocal microscopes", "confocal microscope"),
            ("ultrasound system", "ultrasound machine"),
            ("thermocycler", "thermal cycler"),
            # wording variants found by fuzzy-matching the 21 shards
            ("shaker incubator", "incubator shaker"),
            ("calliper", "caliper"),
            ("automatic hematology analyzer", "automated hematology analyzer"),
            ("stereotactic apparatus", "stereotaxic apparatus"),
            ("spinning disc confocal microscope", "spinning disk confocal microscope"),
            ("fluorescence plate reader", "fluorescence microplate reader"),
            ("chemiluminescent immunoassay analyzer", "chemiluminescence immunoassay analyzer"),
            ("laser diode", "diode laser"),
        ],
    )
    def test_mechanical_variants_share_a_key(self, a, b):
        assert instrument_class_key(a) == instrument_class_key(b)

    def test_missing(self):
        assert instrument_class_key(None) == ""
        assert instrument_class(None) is None


class TestInstrumentClass:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("nmr spectrometer", "NMR spectrometer"),
            ("nuclear magnetic resonance spectrometer", "NMR spectrometer"),
            ("NMR", "NMR spectrometer"),
            ("mri scanner", "MRI scanner"),
            ("magnetic resonance imaging system", "MRI scanner"),
            ("ct scanner", "CT scanner"),
            ("computed tomography scanner", "CT scanner"),
            ("plate reader", "plate reader"),
            ("multimode microplate reader", "plate reader"),
            ("qPCR system", "real-time PCR system"),
            ("real-time PCR thermal cycler", "real-time PCR system"),
            ("thermocycler", "thermal cycler"),
            ("ftir spectrometer", "FTIR spectrometer"),
            ("fourier transform infrared spectrophotometer", "FTIR spectrometer"),
            ("XRD", "X-ray diffractometer"),
            ("field emission scanning electron microscope", "scanning electron microscope"),
            ("FESEM", "scanning electron microscope"),
            ("HRTEM", "transmission electron microscope"),
            ("scanning transmission electron microscope", "scanning transmission electron microscope"),
            ("light microscope", "optical microscope"),
            ("GC-MS", "GC-MS"),
            ("gas chromatograph-mass spectrometer", "GC-MS"),
            ("freeze dryer", "lyophilizer"),
            ("fluorometer", "fluorescence spectrometer"),
            ("IR spectrometer", "FTIR spectrometer"),
            ("HPLC column", "HPLC"),
            ("PPMS", "physical property measurement system"),
            ("ultrasound system", "ultrasound scanner"),
            ("gel documentation system", "gel imaging system"),
            ("ph meter", "pH meter"),
        ],
    )
    def test_synonyms(self, raw, expected):
        assert instrument_class(raw) == expected

    @pytest.mark.parametrize(
        "a,b",
        [
            ("scanning electron microscope", "transmission electron microscope"),
            ("scanning transmission electron microscope", "transmission electron microscope"),
            ("cryo-electron microscope", "transmission electron microscope"),
            ("ultracentrifuge", "centrifuge"),
            ("analytical balance", "weighing scale"),
            ("micro-computed tomography scanner", "computed tomography scanner"),
            ("magnetic resonance imaging scanner", "nuclear magnetic resonance spectrometer"),
            # look-alike names of different instruments
            ("colorimeter", "calorimeter"),
            ("spirometer", "respirometer"),
            ("hydrometer", "hygrometer"),
            ("milling machine", "milking machine"),
            ("rain gauge", "strain gauge"),
            ("gel imaging system", "cell imaging system"),
            ("microplate reader", "plate"),
        ],
    )
    def test_distinct_classes_stay_apart(self, a, b):
        assert instrument_class(a) != instrument_class(b)

    def test_unaliased_falls_back_to_key(self):
        assert instrument_class("high shear mixer") == instrument_class_key("high shear mixer")


def test_slug():
    assert slug("Thermo Fisher Scientific") == "thermo-fisher-scientific"
    assert slug("UV-Vis spectrophotometer") == "uv-vis-spectrophotometer"
    assert slug("bioMérieux") == "biomerieux"
