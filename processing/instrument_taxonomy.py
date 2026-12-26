"""Instrument classes for the BenchSignal taxonomy step.

The extraction stores ``instrument_type`` as free text ("real-time PCR system", "qPCR system",
"real-time pcr machine", ...). This module maps each one to an ``instrument_class`` in two steps:

1. ``instrument_class_key`` - mechanical: case, accents, British spellings, plurals, hyphens and
   spacing, "-ometry"/"-oscopy" nouns to the instrument ("flow cytometry system" -> flow cytometer),
   and generic trailing words (system, instrument, machine, device, apparatus, unit, ...).
2. ``instrument_class`` - curated synonyms and abbreviations (NMR, MRI, CT, qPCR, FTIR, XRD, ...).

Unaliased types fall back to their key; ``scripts/build_taxonomy.py`` gives each key a display
name (its most common spelling) and writes the ``instrument_classes`` table.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

_BRITISH = [
    (r"analyser", "analyzer"), (r"lyophiliser", "lyophilizer"), (r"steriliser", "sterilizer"),
    (r"homogeniser", "homogenizer"), (r"colour", "color"), (r"centre", "center"), (r"fibre", "fiber"),
    (r"haemat", "hemat"), (r"haemo", "hemo"), (r"litre", "liter"),
    (r"fluorimeter", "fluorometer"), (r"thermocycler", "thermal cycler"), (r"thermo cycler", "thermal cycler"),
]
# same instrument, different wording (regex on the lower-cased text, applied in order)
_PHRASES = [
    (r"\bcalliper", "caliper"), (r"\bhemacytometer", "hemocytometer"), (r"\bstereotactic\b", "stereotaxic"),
    (r"\bdermoscope\b", "dermatoscope"), (r"\bdisc\b", "disk"), (r"\bclimatic\b", "climate"),
    (r"\bdissection microscope", "dissecting microscope"), (r"\belectroanatomic\b", "electroanatomical"),
    (r"\bautomatic\b", "automated"), (r"\bchemiluminescent\b", "chemiluminescence"), (r"\bblotting\b", "blot"),
    (r"\bmeasurement unit\b", "measure unit"), (r"\btesting system\b", "test system"),
    (r"\bgamma[\s\-]ray\b", "gamma"), (r"\blaminar air[\s\-]?flow\b", "laminar flow"),
    (r"(?<!micro)\bplate reader\b", "microplate reader"), (r"\bradiograph system\b", "radiography system"),
    (r"\bcircular dichroism spectropolarimeter\b", "circular dichroism spectrometer"),
    (r"\bshaker incubator\b", "incubator shaker"), (r"\bshaking incubator\b", "incubator shaker"),
    (r"\bfluorescence inverted microscope\b", "inverted fluorescence microscope"),
    (r"\bultrasound doppler\b", "doppler ultrasound"), (r"\blaser diode\b", "diode laser"),
    (r"\brobot arm\b", "robotic arm"), (r"\bepifluorescence microscope\b", "fluorescence microscope"),
]
# technique nouns -> the instrument that does it
_WORD_MAP = {
    "cytometry": "cytometer", "spectroscopy": "spectrometer", "spectrometry": "spectrometer",
    "microscopy": "microscope", "chromatography": "chromatograph", "calorimetry": "calorimeter",
    "diffraction": "diffractometer", "echocardiography": "echocardiograph",
    "electrocardiography": "electrocardiograph", "electroencephalography": "electroencephalograph",
    "electromyography": "electromyograph", "ultrasonography": "ultrasound", "sonography": "ultrasound",
    "photometry": "photometer", "fluorometry": "fluorometer", "spectrophotometry": "spectrophotometer",
    "spectrofluorimeter": "spectrofluorometer", "rheometry": "rheometer", "viscometry": "viscometer",
    "voltammetry": "potentiostat", "ellipsometry": "ellipsometer", "interferometry": "interferometer",
    "thermogravimetry": "thermogravimetric",
}
_GENERIC_TAIL = {"system", "instrument", "machine", "device", "apparatus", "unit", "equipment",
                 "platform", "setup", "set", "tool", "module", "assembly"}
_NO_SINGULAR = {"gas", "ms", "xps", "aas", "afm", "sem", "tem", "dls", "lens", "nucleus", "plus", "analysis",
                "bus", "status", "chassis", "apparatus", "series", "species", "ups", "gps", "ets", "electrophoresis",
                "ppms", "dls", "eds", "icpms", "lcms", "gcms", "lcmsms"}


def _singular(tok: str) -> str:
    if tok in _NO_SINGULAR or len(tok) <= 3:
        return tok
    if tok.endswith("ies"):
        return tok[:-3] + "y"
    if re.search(r"(x|ch|sh|ss)es$", tok):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def instrument_class_key(raw: Optional[str]) -> str:
    """Compact key for a free-text instrument type ('' if missing)."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    s = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s).replace("&", " and ")
    for a, b in _BRITISH:
        s = s.replace(a, b)
    for a, b in _PHRASES:
        s = re.sub(a, b, s)
    s = re.sub(r"\bx[\s\-]?rays?\b", "xray", s)
    s = re.sub(r"\b(uv|ultraviolet)[\s\-/]*(vis|visible)\b", "uvvis", s)
    s = re.sub(r"\breal[\s\-]?time\b", "realtime", s)
    toks = re.sub(r"[^a-z0-9 ]+", " ", s).split()
    if not toks:
        return ""
    toks = [_WORD_MAP.get(t, t) for t in toks]
    toks[-1] = _singular(toks[-1])
    while len(toks) > 1 and toks[-1] in _GENERIC_TAIL:
        toks.pop()
        toks[-1] = _singular(_WORD_MAP.get(toks[-1], toks[-1]))
    return "".join(toks)


# curated synonyms: class name -> keys (exact match on instrument_class_key)
_SYNONYMS: dict[str, list[str]] = {
    "NMR spectrometer": ["nmr", "nmrspectrometer", "nuclearmagneticresonance", "nuclearmagneticresonancespectrometer",
                         "ftnmrspectrometer", "fouriertransformnmrspectrometer"],
    "MRI scanner": ["mri", "mriscanner", "magneticresonanceimaging", "magneticresonanceimagingscanner",
                    "magneticresonanceimager", "magneticresonancescanner", "mrscanner"],
    "CT scanner": ["ct", "ctscanner", "computedtomography", "computedtomographyscanner", "computerizedtomographyscanner",
                   "computedtomographyct", "multidetectorcomputedtomographyscanner", "multislicecomputedtomographyscanner"],
    "PET scanner": ["pet", "petscanner", "positronemissiontomography", "positronemissiontomographyscanner"],
    "PET/CT scanner": ["petct", "petctscanner", "positronemissiontomographycomputedtomographyscanner"],
    "ultrasound scanner": ["ultrasound", "ultrasoundscanner", "ultrasoundimaging", "ultrasoundimager",
                           "ultrasonograph", "diagnosticultrasound", "sonograph"],
    "plate reader": ["microplatereader", "platereader", "multimodeplatereader", "multimodemicroplatereader",
                          "multimodereader", "microplatespectrophotometer", "microplatephotometer", "elisareader",
                          "elisaplatereader", "elisamicroplatereader", "multilabelplatereader", "multiplatereader"],
    "real-time PCR system": ["realtimepcr", "qpcr", "rtqpcr", "qrtpcr", "quantitativepcr", "quantitativerealtimepcr",
                             "realtimepcrthermalcycler", "realtimethermalcycler", "realtimequantitativepcr",
                             "realtimepcrcycler", "realtimepcrdetection", "qpcrthermalcycler", "rtpcr"],
    "thermal cycler": ["thermalcycler", "pcrthermalcycler", "pcr", "gradientthermalcycler", "pcrcycler"],
    "sequencer": ["sequencer", "dnasequencer", "nextgenerationsequencer", "ngs", "ngssequencer",
                  "highthroughputsequencer", "massivelyparallelsequencer"],
    "UV-Vis spectrophotometer": ["uvvisspectrophotometer", "uvvisspectrometer", "uvvis", "uvspectrophotometer",
                                 "uvvisabsorptionspectrometer", "uvvisnirspectrophotometer"],
    "FTIR spectrometer": ["ftir", "ftirspectrometer", "ftirspectrophotometer", "fouriertransforminfraredspectrometer",
                          "fouriertransforminfraredspectrophotometer", "fouriertransforminfrared", "infraredspectrometer",
                          "irspectrometer", "irspectrophotometer", "infraredspectrophotometer"],
    "X-ray diffractometer": ["xrd", "xraydiffractometer", "powderxraydiffractometer", "xrddiffractometer",
                             "pxrd", "xraypowderdiffractometer"],
    "X-ray photoelectron spectrometer": ["xps", "xrayphotoelectronspectrometer"],
    "X-ray fluorescence spectrometer": ["xrf", "xrayfluorescencespectrometer", "xrayfluorescenceanalyzer"],
    "energy-dispersive X-ray spectrometer": ["eds", "edx", "edxspectrometer", "edsdetector", "edxdetector",
                                             "energydispersivexrayspectrometer", "energydispersivexraydetector",
                                             "energydispersivespectrometer", "energydispersivexrayspectrometerdetector",
                                             "energydispersivexrayspectroscopydetector"],
    "scanning electron microscope": ["sem", "scanningelectronmicroscope", "fieldemissionscanningelectronmicroscope",
                                     "fesem", "fieldemissionsem", "fegsem"],
    "transmission electron microscope": ["tem", "transmissionelectronmicroscope", "hrtem",
                                         "highresolutiontransmissionelectronmicroscope"],
    "scanning transmission electron microscope": ["stem", "scanningtransmissionelectronmicroscope"],
    "cryo-electron microscope": ["cryoem", "cryoelectronmicroscope", "cryotransmissionelectronmicroscope",
                                 "cryogenictransmissionelectronmicroscope", "cryotem", "electroncryomicroscope"],
    "atomic force microscope": ["afm", "atomicforcemicroscope"],
    "confocal microscope": ["confocalmicroscope", "confocallaserscanningmicroscope", "clsm", "laserscanningconfocalmicroscope",
                            "confocal", "confocallaserscanning"],
    "optical microscope": ["lightmicroscope", "opticalmicroscope"],
    "HPLC": ["hplc", "highperformanceliquidchromatograph", "highpressureliquidchromatograph", "hplccolumn"],
    "UHPLC": ["uhplc", "uplc", "ultrahighperformanceliquidchromatograph", "ultraperformanceliquidchromatograph",
              "ultrahighpressureliquidchromatograph"],
    "liquid chromatograph": ["lc", "liquidchromatograph"],
    "gas chromatograph": ["gc", "gaschromatograph"],
    "GC-MS": ["gcms", "gaschromatographmassspectrometer"],
    "LC-MS": ["lcms", "liquidchromatographmassspectrometer"],
    "LC-MS/MS": ["lcmsms", "liquidchromatographtandemmassspectrometer"],
    "ICP-MS": ["icpms", "inductivelycoupledplasmamassspectrometer"],
    "ICP-OES": ["icpoes", "icpaes", "inductivelycoupledplasmaopticalemissionspectrometer",
                "inductivelycoupledplasmaatomicemissionspectrometer"],
    "mass spectrometer": ["ms", "massspectrometer"],
    "flow cytometer": ["flowcytometer"],
    "cell sorter": ["cellsorter", "facs", "fluorescenceactivatedcellsorter", "flowcytometriccellsorter"],
    "fluorescence spectrometer": ["fluorescencespectrometer", "fluorescencespectrophotometer", "spectrofluorometer",
                                  "fluorometer"],
    "atomic absorption spectrometer": ["aas", "atomicabsorptionspectrometer", "atomicabsorptionspectrophotometer"],
    "differential scanning calorimeter": ["dsc", "differentialscanningcalorimeter"],
    "thermogravimetric analyzer": ["tga", "thermogravimetricanalyzer", "thermogravimetric"],
    "dynamic light scattering instrument": ["dls", "dynamiclightscattering", "dynamiclightscatteringinstrument",
                                            "dynamiclightscatteringanalyzer"],
    "Raman spectrometer": ["raman", "ramanspectrometer"],
    "electrocardiograph": ["ecg", "ekg", "electrocardiograph", "electrocardiogram"],
    "electroencephalograph": ["eeg", "electroencephalograph", "electroencephalogram"],
    "echocardiograph": ["echocardiograph", "echocardiographic", "echo"],
    "gel imaging system": ["gelimaging", "geldocumentation", "geldoc", "gelimager", "geldocumentationimaging",
                           "gelimagingsystem"],
    "chemiluminescence imager": ["chemiluminescenceimager", "chemiluminescenceimaging", "chemiluminescentimager",
                                 "chemiluminescentimaging", "westernblotimaging", "westernblotimager"],
    "gel electrophoresis system": ["electrophoresis", "gelelectrophoresis", "agarosegelelectrophoresis"],
    "centrifuge": ["centrifuge", "refrigeratedcentrifuge", "benchtopcentrifuge", "highspeedcentrifuge",
                   "highspeedrefrigeratedcentrifuge", "tabletopcentrifuge"],
    "sonicator": ["sonicator", "ultrasonicator", "ultrasonicprocessor", "probesonicator", "ultrasonichomogenizer"],
    "ultrasonic bath": ["ultrasonicbath", "ultrasoniccleaner", "sonicationbath", "ultrasoniccleaningbath"],
    "lyophilizer": ["freezedryer", "lyophilizer"],
    "rotary evaporator": ["rotaryevaporator", "rotavap", "rotovap"],
    "weighing scale": ["weighingscale", "scale", "digitalscale", "electronicscale", "bodyweightscale", "digitalweighingscale"],
    "balance": ["balance", "electronicbalance", "precisionbalance", "digitalbalance"],
    "caliper": ["caliper", "verniercaliper", "digitalcaliper"],
    "microcontroller": ["microcontroller", "microcontrollerboard"],
    "GPU": ["gpu", "graphicsprocessing", "graphicscard"],
    "microvolume spectrophotometer": ["nanodropspectrophotometer", "nanodrop", "microvolumespectrophotometer"],
    "blood pressure monitor": ["bloodpressuremonitor", "sphygmomanometer"],
    "pH meter": ["phmeter"],
    # groups carried over from the original instrument_mapping_dict.json
    "physical property measurement system": ["ppms", "physicalpropertymeasurement"],
    "SQUID magnetometer": ["squid", "squidmagnetometer"],
    "lock-in amplifier": ["lockinamplifier"],
    "source meter": ["sourcemeter", "sourcemeasure", "smu"],
    "dilution refrigerator": ["dilutionrefrigerator", "he3he4dilutionrefrigerator", "he4hedilutionrefrigerator"],
    "density functional theory": ["dft", "densityfunctionaltheory", "densityfunctionaltheorydft"],
    "western blot": ["westernblot"],
}
_SYN_INDEX = {k: cls for cls, keys in _SYNONYMS.items() for k in keys}


def instrument_class(raw: Optional[str]) -> Optional[str]:
    """Canonical instrument class for a raw instrument_type (curated name, or the key if unaliased)."""
    key = instrument_class_key(raw)
    if not key:
        return None
    return _SYN_INDEX.get(key, key)


def is_curated(cls: Optional[str]) -> bool:
    return cls in _SYNONYMS


def slug(name: str) -> str:
    """URL-safe id for a vendor or class name."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = s.replace("+", " plus ").replace("/", "-")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")
