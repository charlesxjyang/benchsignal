"""Vendor de-duplication for the BenchSignal dataset.

The extraction stores ``vendor_as_written`` verbatim, so one company appears under many
spellings ("Thermo Fisher Scientific", "Thermo Scientific", "ThermoFisher", "Thermo", ...).
This module collapses them in three layers:

1. ``vendor_key``      - mechanical: case, accents, punctuation, legal suffixes, locations.
2. ``canonical_vendor`` - curated: the operating company that sells the instrument in 2026,
   including acquired brands (FEI -> Thermo Fisher, Varian NMR -> Agilent) and a few names
   whose 2026 owner depends on the instrument (Philips, Varian, GE, Siemens, PerkinElmer, ...).
   v1 covers 2026 papers only, so one owner per brand is enough; no ownership history is kept.
3. ``parent_company``   - optional group roll-up (SCIEX, Beckman Coulter -> Danaher). Not used in
   the published dataset, which stops at the operating company.

The dataset applies these through ``processing/taxonomy.py``, which reads
``vendor_mapping_dict.json`` first (exact spellings, editable) and falls back to the rules here.

``instrument_family`` buckets free-text ``instrument_type`` values for the families used in
the analyses (NMR, TEM, STEM, cryo-EM, SEM).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# --------------------------------------------------------------------------------------
# Layer 1: mechanical key
# --------------------------------------------------------------------------------------

_LEGAL = {
    "inc", "incorporated", "ltd", "limited", "co", "corp", "corporation", "company", "gmbh",
    "ag", "sa", "srl", "llc", "plc", "kk", "bv", "nv", "spa", "pty", "pvt", "sas", "ltda",
    "kg", "se", "oy", "ab", "as", "sl", "sarl", "lp", "private", "and", "mbh",
}
_LOCATIONS = {
    "usa", "us", "uk", "germany", "japan", "china", "france", "italy", "switzerland",
    "netherlands", "canada", "australia", "korea", "india", "spain", "sweden", "denmark",
    "austria", "belgium", "israel", "finland", "norway", "taiwan", "singapore", "brazil",
    "america", "england", "deutschland", "europe", "international",
}


def vendor_key(raw: Optional[str]) -> str:
    """Return a compact, punctuation-free key for a vendor string ('' if missing)."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    raw = raw.replace("\u00d7", "x")  # "10\u00d7 Genomics": the multiplication sign has no ASCII fold
    s = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    if not s.lstrip().startswith("becton"):
        s = s.split(",")[0]  # "Bruker, Billerica, MA, USA" -> "Bruker"
    toks = re.sub(r"[^a-z0-9 ]+", "", s.replace("-", "").replace("/", " ")).split()
    if not toks:
        toks = re.sub(r"[^a-z0-9 ]+", " ", raw.lower()).split()
    # strip trailing legal suffixes / locations, but never down to nothing
    while len(toks) > 1 and (toks[-1] in _LEGAL or toks[-1] in _LOCATIONS):
        toks.pop()
    if len(toks) > 1 and toks[0] == "the":
        toks.pop(0)
    return "".join(toks)


# --------------------------------------------------------------------------------------
# Layer 2: curated aliases (regex on the key -> operating company today)
# --------------------------------------------------------------------------------------

_ALIASES: list[tuple[str, str]] = [
    # Thermo Fisher: Thermo Scientific, Applied Biosystems, Invitrogen, FEI, Life Tech, ...
    (r"therm?o?f[iy]s?c?h?h?e?r.*|thermofihser|thermosci.*|thermo|thermo(electron|finnigan|nicolet"
     r"|labsystems|savant|orion|forma|dionex|haake|optek|jarrellash|fei|cubed).*|thermos?fisher.*"
     r"|appliedbiosystems.*|abi|abiprism|invitrogen.*|lifetechnologies.*|iontorrent.*|gibco.*"
     r"|fei|fei(company|co|comp|tecnai|titan|thermo.*|usa|europe|eindhoven|nanoport|ltd|technologies).*"
     r"|feicompany.*|nanodrop.*|nicolet.*|dionex.*|fisherscientific.*|fisher|affymetrix.*|finnigan.*"
     r"|tfs|thermalfisher.*|thermos(fisher|scientific).*|termofisher.*|thermovg.*|(pe)?appliedbiosystem.*|molecularprobes.*", "Thermo Fisher Scientific"),
    (r"agilent.*|biotek.*|bioteck.*|dako.*|seahorse.*|cary|varianinc|varianassociates", "Agilent Technologies"),
    (r"bruc?ker.*|jpk.*|nanostring.*", "Bruker"),
    (r"s(c)?himad?[sz]u.*|shimazu.*", "Shimadzu"),
    (r"bio?rad.*", "Bio-Rad"),
    (r"(carl|karl)?zeiss.*|leo|leoelectronmicroscopy|geminisem", "Zeiss"),
    (r"leicabiosystem.*", "Leica Biosystems"),
    (r"leica.*|bioptigen.*", "Leica Microsystems"),
    (r"evident.*", "Evident"),
    (r"nikon.*", "Nikon"),
    (r"jeol.*|joel|jeoldatum", "JEOL"),
    (r"revvity.*|xenogen.*|caliper(lifescience|science).*|caliperperkinelmer.*", "Revvity"),
    (r"hitachi?.*", "Hitachi High-Tech"),
    (r"waters.*|micromass.*", "Waters"),
    (r"tainstrument.*", "TA Instruments"),
    (r"wyatt.*", "Wyatt Technology"),
    (r"beckman.*|coulter", "Beckman Coulter"),
    (r"bd|bd(biosciences?|accuri|facs.*|diagnostics?|medical|biosciencesus)|becton.*|beckton.*", "BD"),
    (r"(ab)?sciex.*|appliedbiosystemsmdssciex", "SCIEX"),
    (r"cytiva.*|gelifesciences.*|gehealthcarelifesciences.*|amersham.*|pharmacia.*|biacore.*", "Cytiva"),
    (r"rigaku.*|rikagu|riguka.*", "Rigaku"),
    (r"tecan.*", "Tecan"),
    (r"moleculardevice.*", "Molecular Devices"),
    (r"roche.*|hoffmannlaroche.*", "Roche"),
    (r"thorlabs.*", "Thorlabs"),
    (r"jasco.*", "JASCO"),
    (r"eppendorf.*", "Eppendorf"),
    (r"mettler.*|met+l?er+toledo.*", "Mettler Toledo"),
    (r"malvern.*|panalytic.*|pananalytic.*|empyrean.*", "Malvern Panalytical"),
    (r"antonpa+r+.*|paar|quantachrome.*", "Anton Paar"),
    (r"qu?iagen.*", "Qiagen"),
    (r"horiba.*|jobinyvon.*", "Horiba"),
    (r"licor.*", "LI-COR"),
    (r"keyence.*", "Keyence"),
    (r"biomerieux.*", "bioMérieux"),
    (r"illumina.*", "Illumina"),
    (r"sar?torius.*", "Sartorius"),
    (r"gatan.*", "Gatan"),
    (r"oxfordnanopore.*|ont", "Oxford Nanopore Technologies"),
    (r"oxfordinstrument.*|oxford", "Oxford Instruments"),
    (r"(merck)?mill?ipore.*|milliporesigma.*|sigma|sigmaaldrich.*|merck|merckkgaa|supelco.*", "Merck"),
    (r"koni[ck]aminolta.*|minolta.*", "Konica Minolta"),
    (r"hamamatsu.*", "Hamamatsu"),
    (r"pacbio.*|pacificbiosciences.*", "PacBio"),
    (r"mgi.*|bgi.*", "MGI"),
    (r"10xgenomics.*|10x", "10x Genomics"),
    (r"cytek.*|amnis.*", "Cytek"),
    (r"hanna.*", "Hanna Instruments"),
    (r"omron.*", "Omron"),
    (r"abbott.*", "Abbott"),
    (r"polar(electro)?.*", "Polar"),
    (r"rwd.*", "RWD Life Science"),
    (r"quorum.*", "Quorum Technologies"),
    (r"chinstrument.*|chi|chenhua.*", "CH Instruments"),
    (r"nationalinstruments.*|ni", "National Instruments"),
    (r"(fujifilm)?visualsonics.*|fujifilm.*|fuji", "Fujifilm"),
    (r"bmg.*", "BMG Labtech"),
    (r"netzsch.*", "Netzsch"),
    (r"retsch.*|retch|retsh|restech", "Retsch"),
    (r"ocean(optics|insight).*", "Ocean Insight"),
    (r"kruss.*", "Krüss"),
    (r"zwick.*", "ZwickRoell"),
    (r"medtronic.*", "Medtronic"),
    (r"sysmex.*", "Sysmex"),
    (r"mindray.*", "Mindray"),
    (r"keysight.*", "Keysight"),
    (r"keithley.*", "Keithley"),
    (r"instron.*", "Instron"),
    (r"tescan.*", "TESCAN"),
    (r"micromer?itics.*|micrometrics.*", "Micromeritics"),
    (r"miltenyi.*", "Miltenyi Biotec"),
    (r"analytikjena.*", "Analytik Jena"),
    (r"canonmedical.*|toshibamedical.*", "Canon Medical Systems"),
    (r"siemenshealth.*|siemensmedical.*", "Siemens Healthineers"),
    (r"philipshealthcare.*|philipsmedical.*", "Philips"),
    (r"varianmedical.*", "Varian Medical Systems"),
    (r"gemedical.*|gehealthcare.*|gehc", "GE HealthCare"),
]
_ALIASES_RE = [(re.compile(rf"^(?:{pat})$"), name) for pat, name in _ALIASES]

_MEDICAL = re.compile(
    r"\bmri\b|magnetic resonance imag|tomograph|\bct\b|ultrasound|echocardiograph|\bpet\b|"
    r"x-ray (imaging|system|machine|unit|tube|generator)|radiograph|mammograph|angiograph|"
    r"fluoroscop|densitometer|absorptiometry|linear accelerator|linac|radiotherap|"
    r"patient monitor|anesthesia|ventilator|electrocardiograph|scanner$|immunoassay|"
    r"clinical chemistry|hematology|endoscop|ophthalm|treatment planning",
    re.I,
)
_EM = re.compile(r"electron micro|\btem\b|\bsem\b|focused ion beam|cryo-?em", re.I)
_XRAY_LAB = re.compile(r"diffract|x-ray fluorescence|\bxrd\b|\bxrf\b", re.I)
_LAB_LIFESCI = re.compile(
    r"chromatograph|fplc|akta|surface plasmon|biacore|imag(er|ing system)|gel|western|"
    r"chemiluminescence|phosphor|typhoon|spectrophotometer|plate reader|electrophoresis|"
    r"cell counter|bioreactor|scintillation",
    re.I,
)
_LEICA_PATHOLOGY = re.compile(r"cryostat|(?<!ultra)microtome|stainer|tissue processor|slide scanner|embedding|coverslip", re.I)
_ULTRAMICROTOME = re.compile(r"ultramicrotome", re.I)
_MICROTOME = re.compile(r"microtome|cryostat", re.I)
# Veeco sold its AFM / surface metrology business (incl. Digital Instruments, Dektak, Wyko) to Bruker in 2010
_SURFACE_METROLOGY = re.compile(r"atomic force|\bafm\b|scanning probe|tunnel|profilom|profiler|interfer|nanoindent|cantilever|probe microscop", re.I)
_SEQUENCER = re.compile(r"sequenc", re.I)
# Revvity took PerkinElmer's life-science instruments in 2023; the analytical line kept the PerkinElmer name
_REVVITY = re.compile(r"plate reader|microplate|multimode|multilabel|in vivo|\bivis\b|high[- ]content|imaging system|imager|"
                      r"scintillation|liquid handl|luminometer|gamma counter|cell counter|nucleic acid extract", re.I)
# Evident took Olympus's microscopes in 2022; Olympus kept endoscopes and other medical devices
_OLYMPUS_MEDICAL = re.compile(r"endoscop|gastroscop|colonoscop|bronchoscop|laparoscop|cystoscop|ureteroscop|duodenoscop|"
                              r"video processor|electrosurg|ultrasound", re.I)
# Hitachi's diagnostic imaging business went to Fujifilm in 2021
_IMAGING = re.compile(r"\bmri\b|magnetic resonance imag|tomograph|\bct\b|ultrasound|echocardiograph|x-ray (imaging|system)|"
                      r"radiograph|mammograph|angiograph|fluoroscop", re.I)
_GC_MS = re.compile(r"chromatograph|mass spec|\bgc\b|\blc\b", re.I)


def _contextual(key: str, itype: str) -> Optional[str]:
    """Owners of a few names depend on the instrument they appear with."""
    if key.startswith(("philip", "phillip")):
        if _EM.search(itype):
            return "Thermo Fisher Scientific"  # Philips EM -> FEI (1997) -> Thermo Fisher (2016)
        if _XRAY_LAB.search(itype):
            return "Malvern Panalytical"  # Philips Analytical -> PANalytical (2002)
        return "Philips"
    if re.fullmatch(r"varian.*", key):
        return "Varian Medical Systems" if _MEDICAL.search(itype) else "Agilent Technologies"
    if re.fullmatch(r"sie?mens.*", key):
        if _MEDICAL.search(itype):
            return "Siemens Healthineers"
        if _XRAY_LAB.search(itype):
            return "Bruker"  # Siemens analytical X-ray -> Bruker AXS (1997)
        return "Siemens"
    if re.fullmatch(r"ge|generalelectric.*|gehealthcare.*|gemedical.*", key):
        if _MEDICAL.search(itype):
            return "GE HealthCare"
        if _LAB_LIFESCI.search(itype):
            return "Cytiva"  # GE Healthcare Life Sciences -> Cytiva (2020)
        return "GE HealthCare" if key != "ge" else "GE"
    if re.fullmatch(r"toshiba.*", key):
        return "Canon Medical Systems" if _MEDICAL.search(itype) else "Toshiba"
    if re.fullmatch(r"canon.*", key):
        return "Canon Medical Systems" if _MEDICAL.search(itype) else "Canon"
    if key == "oxford" and _SEQUENCER.search(itype):
        return "Oxford Nanopore Technologies"
    if re.fullmatch(r"hp|hewlettpackard.*", key):
        return "Agilent Technologies" if _GC_MS.search(itype) else "HP"
    if key in ("leica", "leicamicrosystems") and _LEICA_PATHOLOGY.search(itype):
        return "Leica Biosystems"
    if re.fullmatch(r"p[ea][lr]kins?el[e]?mer.*|perkin.*elmer.*", key):
        return "Revvity" if _REVVITY.search(itype) else "PerkinElmer"
    if key.startswith("olympus"):
        return "Olympus" if ("medical" in key or _OLYMPUS_MEDICAL.search(itype)) else "Evident"
    if key.startswith("hitachi") and _IMAGING.search(itype):
        return "Fujifilm"
    if key.startswith("digitalinstrument") and _SURFACE_METROLOGY.search(itype):
        return "Bruker"
    if key.startswith("veeco") and (_SURFACE_METROLOGY.search(itype) or "wyko" in key or "bruker" in key):
        return "Bruker"
    if key.startswith("reichert") and _MICROTOME.search(itype):
        # Reichert-Jung microtomes went to Leica; Reichert Technologies (tonometers) is a separate company
        return "Leica Microsystems" if _ULTRAMICROTOME.search(itype) else "Leica Biosystems"
    return None


def canonical_vendor(raw: Optional[str], instrument_type: Optional[str] = None) -> Optional[str]:
    """Map a raw vendor string to a canonical operating-company name.

    Unknown vendors fall back to their mechanical key, so they still merge with
    case/punctuation/suffix variants of themselves.
    """
    key = vendor_key(raw)
    if not key:
        return None
    ctx = _contextual(key, instrument_type or "")
    if ctx:
        return ctx
    for rx, name in _ALIASES_RE:
        if rx.match(key):
            return name
    return key


# --------------------------------------------------------------------------------------
# Layer 3: group roll-up
# --------------------------------------------------------------------------------------

_PARENT = {
    "Beckman Coulter": "Danaher", "Leica Microsystems": "Danaher", "Leica Biosystems": "Danaher",
    "SCIEX": "Danaher", "Molecular Devices": "Danaher", "Cytiva": "Danaher",
    "TA Instruments": "Waters", "Wyatt Technology": "Waters",
    "Gatan": "AMETEK", "Keithley": "Fortive", "Varian Medical Systems": "Siemens Healthineers",
    "Canon Medical Systems": "Canon",
}


def parent_company(vendor: Optional[str]) -> Optional[str]:
    if vendor is None:
        return None
    return _PARENT.get(vendor, vendor)


# --------------------------------------------------------------------------------------
# Instrument families used in the BenchSignal claims
# --------------------------------------------------------------------------------------

_NMR = re.compile(r"\bnmr\b|nuclear magnetic resonance", re.I)
_NMR_EXCLUDE = re.compile(r"imag|tomograph|scanner|logging|gyroscope|body composition|lipoprotein|profiling|coil|console|probe", re.I)
_TD_NMR = re.compile(r"low[- ]field|relaxometer|analy[sz]er|time[- ]domain|field[- ]cycling", re.I)


def instrument_family(instrument_type: Optional[str]) -> Optional[str]:
    """Bucket a free-text instrument_type into NMR / TEM / STEM / cryo-EM / SEM (else None)."""
    if not isinstance(instrument_type, str):
        return None
    t = instrument_type.lower()
    if _NMR.search(t) and not _NMR_EXCLUDE.search(t):
        return "TD/low-field NMR" if _TD_NMR.search(t) else "NMR spectrometer"
    if re.search(r"cryo[- ]?(electron|em\b|tem\b|transmission)|electron cryo", t):
        return "cryo-EM"
    if re.search(r"scanning transmission electron|\bstem\b", t):
        return "STEM"
    if re.search(r"transmission electron|\btem\b|\bhrtem\b", t):
        return "TEM"
    if re.search(r"scanning electron|\bsem\b|\bfesem\b|\bfe-sem\b", t):
        return "SEM"
    return None
