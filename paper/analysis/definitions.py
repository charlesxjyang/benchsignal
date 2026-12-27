"""What counts as cryo-EM, TEM and a vendor's home country in the paper's analyses.

Rules read only what the extraction recorded (instrument type, technique, model, printed address).
"""

from __future__ import annotations

import re
from typing import Optional

_CRYO_MODEL = re.compile(r"krios|glacios|arctica|cryo[- ]?arm|\btundra\b", re.I)
_CRYO_TYPE = re.compile(r"cryo\w*[- ]*(transmission[- ]*)?(electron|t?em\b|et\b)|electron cryo", re.I)
_CRYO_TECHNIQUE = re.compile(r"cryo\w*[- ]*(transmission[- ]*)?(electron|t?em\b|et\b)|electron cryo", re.I)
_MICROSCOPE = re.compile(r"microscop|\bt?em\b|electron tomograph", re.I)
_TRANSMISSION_OR_GENERIC = re.compile(r"transmission electron|\b(hr)?tem\b|^(cryo\w*[- ]*)?electron (cryo-?)?microscope$", re.I)
_SCANNING = re.compile(r"scanning electron|\b(fe-?)?sem\b|focused ion|\bfib\b", re.I)
_NOT_A_MICROSCOPE = re.compile(
    r"detector|camera|holder|stage|grid|plung|vitri|microtome|transfer|filter|autoloader|aperture|phase plate|preparation", re.I)
_NOT_A_MICROSCOPE_MODEL = re.compile(r"vitrobot|em gp2?\b|cryoplunge|vitrojet|chameleon", re.I)  # plunge freezers
_STEM = re.compile(r"scanning transmission|\bstem\b", re.I)
_TEM = re.compile(r"transmission electron|\b(hr)?tem\b", re.I)


def is_krios(model: Optional[str]) -> bool:
    return isinstance(model, str) and "krios" in model.lower()


def is_cryo_em(itype: Optional[str], technique: Optional[str] = None, model: Optional[str] = None) -> bool:
    """A transmission electron microscope used for cryo-EM or cryo-ET.

    True when the type says cryo-EM, or the model is a cryo-only product line (Krios, Glacios, Arctica, CRYO ARM,
    Tundra), or a transmission/unspecified electron microscope is listed with a cryo-EM or cryo-ET technique.
    """
    if not isinstance(itype, str) or not _MICROSCOPE.search(itype):
        return False
    if _SCANNING.search(itype) or _NOT_A_MICROSCOPE.search(itype):
        return False
    if isinstance(model, str) and _NOT_A_MICROSCOPE_MODEL.search(model):
        return False
    if _CRYO_TYPE.search(itype) or (isinstance(model, str) and _CRYO_MODEL.search(model)):
        return True
    return bool(isinstance(technique, str) and _CRYO_TECHNIQUE.search(technique) and _TRANSMISSION_OR_GENERIC.search(itype))


def tem_kind(itype: Optional[str], technique: Optional[str] = None, model: Optional[str] = None) -> Optional[str]:
    """'cryo-EM', 'STEM', 'TEM' or None."""
    if is_cryo_em(itype, technique, model):
        return "cryo-EM"
    if not isinstance(itype, str) or _NOT_A_MICROSCOPE.search(itype):
        return None
    if _STEM.search(itype):
        return "STEM"
    return "TEM" if _TEM.search(itype) else None


_COUNTRY = {
    "usa": "US", "us": "US", "united states": "US", "united states of america": "US", "japan": "JP", "germany": "DE",
    "uk": "GB", "united kingdom": "GB", "england": "GB", "scotland": "GB", "great britain": "GB", "china": "CN",
    "pr china": "CN", "peoples republic of china": "CN", "prc": "CN", "switzerland": "CH", "netherlands": "NL",
    "the netherlands": "NL", "france": "FR", "italy": "IT", "korea": "KR", "south korea": "KR", "republic of korea": "KR",
    "sweden": "SE", "denmark": "DK", "austria": "AT", "belgium": "BE", "canada": "CA", "australia": "AU", "india": "IN",
    "israel": "IL", "spain": "ES", "taiwan": "TW", "czech republic": "CZ", "czechia": "CZ", "finland": "FI",
    "norway": "NO", "singapore": "SG", "ireland": "IE", "brazil": "BR", "turkey": "TR", "türkiye": "TR", "poland": "PL",
    "hungary": "HU", "new zealand": "NZ", "iran": "IR", "russia": "RU",
}
_US_STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND "
                 "OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())


def address_country(text: Optional[str]) -> Optional[str]:
    """Country of a printed vendor address, from its last comma-separated part."""
    if not isinstance(text, str) or not text.strip():
        return None
    last = [p for p in text.split(",") if p.strip()][-1:]
    if not last:
        return None
    last = last[0].strip(" .;)")
    if last in _US_STATES:
        return "US"
    return _COUNTRY.get(re.sub(r"\s+", " ", re.sub(r"[.'’]", "", last.lower())).strip())


_AMERICAS = set("AG AR AW BB BM BO BR BS BZ CA CL CO CR CU CW DM DO EC FK GD GF GP GT GY HN HT JM KN KY LC MQ MX NI PA PE PR PY SR SV "
                "SX TT US UY VC VE VG VI".split())
_APAC = set("AF AU BD BN BT CN FJ FM GU HK ID IN JP KH KI KR LA LK MH MM MN MO MV MY NC NP NR NZ PF PG PH PK PW SB SG TH TL TO TV TW "
            "VN VU WS".split())
EUROPE = frozenset("AT BE BG CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IS IT LT LU LV MT NL NO PL PT RO SE SI SK".split())  # EU, UK, CH, NO, IS


def market_region(country: Optional[str]) -> Optional[str]:
    """Americas, APAC or EMEA (Europe, Middle East, Africa, Russia and Central Asia), the split instrument makers report by."""
    if not isinstance(country, str) or not country:
        return None
    return "Americas" if country in _AMERICAS else "APAC" if country in _APAC else "EMEA"
