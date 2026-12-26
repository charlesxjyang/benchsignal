"""Score candidate extractions against reference annotations on the test set.

Only what the dataset counts is scored: instruments and accessories the paper actually used
(entity_kind instrument/instrument_accessory, usage_role used_in_this_work).

Matching a candidate mention to a reference mention needs both:
- a compatible instrument type ("SEM" matches "scanning electron microscope", "NMR" does not match "mass
  spectrometer"); type names are mapped to canonical abbreviations first, and generic words are dropped;
- a nearby position: the two evidence quotes overlap, or sit within 300 characters, in the paper text.
  Alternatively, the same model name with a loosely similar type also counts.
Pairs are assigned greedily, best score first, one-to-one.

    python -m instrument_dataset.eval.score --reference opus_ref --configs haiku_low_full sonnet_med_full
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from rapidfuzz import fuzz

from instrument_dataset.v1.verify import EvidenceLocator, normalize

SCORED_KINDS = {"instrument", "instrument_accessory"}
SCORED_ROLE = "used_in_this_work"
NEAR_CHARS = 300
UNKNOWN = {"", "unknown", "n/a", "na", "none", "not specified", "not stated", "null"}

_CANONICAL = [(re.compile(rf"\b(?:{pattern})\b"), short) for pattern, short in [
    (r"nuclear magnetic resonance", "nmr"),
    (r"scanning transmission electron microscop\w*", "stem"),
    (r"(?:high[- ]resolution )?transmission electron microscop\w*|hr-?tem", "tem"),
    (r"(?:field[- ]emission )?scanning electron microscop\w*|fe-?sem", "sem"),
    (r"x[- ]?ray photoelectron spectr\w*", "xps"),
    (r"(?:powder )?x[- ]?ray diffract\w*|p?xrd", "xrd"),
    (r"fourier[- ]transform infrared|ft-?ir", "ftir"),
    (r"high[- ]performance liquid chromatograph\w*", "hplc"),
    (r"ultra[- ]?(?:high[- ])?performance liquid chromatograph\w*", "uplc"),
    (r"liquid chromatograph\w*[- ](?:tandem )?mass spectrom\w*|lc-?ms(?:/ms)?", "lcms"),
    (r"gas chromatograph\w*[- ]mass spectrom\w*|gc-?ms", "gcms"),
    (r"inductively coupled plasma[- ]mass spectrom\w*|icp-?ms", "icpms"),
    (r"inductively coupled plasma[- ](?:optical|atomic) emission\w*(?: spectr\w*)?|icp-?(?:oes|aes)", "icpoes"),
    (r"mass spectrom\w*|mass spectroscop\w*", "ms"),
    (r"gas chromatograph\w*", "gc"),
    (r"atomic force microscop\w*", "afm"),
    (r"dynamic light scattering", "dls"),
    (r"thermogravimetr\w*|thermo[- ]gravimetr\w*", "tga"),
    (r"differential scanning calorimet\w*", "dsc"),
    (r"ultraviolet[- ]visible|uv[- /]?vis(?:ible)?", "uvvis"),
    (r"flow cytomet\w*|facs", "flowcytometer"),
    (r"confocal(?: laser scanning)? microscop\w*|clsm", "confocal"),
    (r"real[- ]time (?:quantitative )?pcr|quantitative pcr|rt-?q?pcr|qpcr", "qpcr"),
    (r"magnetic resonance imag\w*|mri", "mri"),
    (r"computed tomography|ct scanner", "ct"),
    (r"energy[- ]dispersive x[- ]?ray\w*(?: spectr\w*)?|eds|edx|edxs", "eds"),
]]
_GENERIC = {"system", "systems", "instrument", "instrumentation", "spectrometer", "spectrophotometer", "analyzer",
            "analyser", "device", "apparatus", "machine", "unit", "equipment", "setup", "platform", "spectroscopy",
            "spectrometry", "imaging", "measurement"}


def canonical_type(name: Optional[str]) -> str:
    text = re.sub(r"[^a-z0-9/\- ]+", " ", (name or "").casefold())
    for pattern, short in _CANONICAL:
        text = pattern.sub(short, text)
    tokens = text.replace("/", " ").split()
    kept = [t for t in tokens if t not in _GENERIC]
    return " ".join(kept or tokens)


def type_similarity(a: Optional[str], b: Optional[str]) -> float:
    ca, cb = canonical_type(a), canonical_type(b)
    return fuzz.token_set_ratio(ca, cb) / 100 if ca and cb else 0.0


def _value(text: Optional[str]) -> Optional[str]:
    if text is None or normalize(text) in UNKNOWN:
        return None
    return normalize(text)


def _same(a: Optional[str], b: Optional[str]) -> bool:
    a, b = _value(a), _value(b)
    return bool(a and b) and (a in b or b in a or fuzz.ratio(a, b) >= 85)


@dataclass
class Totals:
    papers: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    vendor_in_reference: int = 0
    vendor_correct: int = 0
    vendor_hallucinated: int = 0
    model_in_reference: int = 0
    model_correct: int = 0
    candidate_mentions: int = 0
    evidence_unverified: int = 0

    def add(self, other: "Totals") -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))

    def summary(self) -> Dict[str, float]:
        ratio = lambda a, b: round(a / b, 3) if b else None
        precision, recall = ratio(self.tp, self.tp + self.fp), ratio(self.tp, self.tp + self.fn)
        f1 = round(2 * precision * recall / (precision + recall), 3) if precision and recall else None
        return {
            "papers": self.papers, "precision": precision, "recall": recall, "f1": f1,
            "vendor_recall": ratio(self.vendor_correct, self.vendor_in_reference),
            "model_recall": ratio(self.model_correct, self.model_in_reference),
            "vendor_hallucination_rate": ratio(self.vendor_hallucinated, self.tp),
            "evidence_unverified_rate": ratio(self.evidence_unverified, self.candidate_mentions),
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
        }


def _scored(mentions: Sequence[dict]) -> List[dict]:
    return [m for m in mentions if m.get("entity_kind") in SCORED_KINDS and m.get("usage_role") == SCORED_ROLE]


def _proximity(a, b) -> float:
    if a.start is None or b.start is None:
        return 0.0
    if a.start < b.end and b.start < a.end:
        return 1.0
    gap = max(a.start, b.start) - min(a.end, b.end)
    return 0.5 if gap <= NEAR_CHARS else 0.0


def _pair_score(cand: dict, ref: dict, cand_span, ref_span) -> Optional[float]:
    similarity = type_similarity(cand.get("instrument_type"), ref.get("instrument_type"))
    near = _proximity(cand_span, ref_span)
    same_model = _same(cand.get("model_as_written"), ref.get("model_as_written"))
    same_vendor = _same(cand.get("vendor_as_written"), ref.get("vendor_as_written"))
    if (similarity >= 0.7 and near > 0) or (same_model and similarity >= 0.4) or (similarity >= 0.9 and same_vendor):
        return similarity + near + same_model
    return None


def score_paper(candidate: Sequence[dict], reference: Sequence[dict], text: str) -> Totals:
    locator = EvidenceLocator(text)
    totals = Totals(papers=1, candidate_mentions=len(candidate))
    totals.evidence_unverified = sum(not locator.locate(m.get("evidence")).verified for m in candidate)
    cands, refs = _scored(candidate), _scored(reference)
    cand_spans = [locator.locate(m.get("evidence")) for m in cands]
    ref_spans = [locator.locate(m.get("evidence")) for m in refs]
    options: List[Tuple[float, int, int]] = []
    for i, c in enumerate(cands):
        for j, r in enumerate(refs):
            score = _pair_score(c, r, cand_spans[i], ref_spans[j])
            if score is not None:
                options.append((score, i, j))
    used_c, used_r = set(), set()
    for _, i, j in sorted(options, reverse=True):
        if i in used_c or j in used_r:
            continue
        used_c.add(i)
        used_r.add(j)
        c, r = cands[i], refs[j]
        if _value(r.get("vendor_as_written")):
            totals.vendor_correct += _same(c.get("vendor_as_written"), r.get("vendor_as_written"))
        elif _value(c.get("vendor_as_written")):
            totals.vendor_hallucinated += 1
        if _value(r.get("model_as_written")):
            totals.model_correct += _same(c.get("model_as_written"), r.get("model_as_written"))
    totals.tp = len(used_c)
    totals.fp = len(cands) - len(used_c)
    totals.fn = len(refs) - len(used_r)
    totals.vendor_in_reference = sum(bool(_value(r.get("vendor_as_written"))) for r in refs)
    totals.model_in_reference = sum(bool(_value(r.get("model_as_written"))) for r in refs)
    return totals


def v0_to_v1_mentions(rows: Sequence[dict]) -> List[dict]:
    """v0 mention rows (from data/v0/mentions) in v1 shape; copied few-shot rows are dropped."""
    return [{
        "entity_kind": "instrument", "usage_role": SCORED_ROLE, "instrument_type": r.get("instrument_type") or "",
        "technique": None, "vendor_as_written": _raw_or_none(r.get("vendor")), "model_as_written": _raw_or_none(r.get("model_or_series")),
        "facility_as_written": None, "vendor_location_as_written": None, "evidence": r.get("evidence") or "",
        "location_in_paper": "methods",
    } for r in rows if not r.get("is_fewshot_row")]


def _raw_or_none(value: Optional[str]) -> Optional[str]:
    return None if value is None or normalize(value) in UNKNOWN else value


# ---------------------------------------------------------------- CLI over run outputs

def profile(rows: Sequence[dict], model: str) -> Dict[str, float]:
    """Per-config extraction profile: parse rate, mentions per paper, token use and batch cost per paper."""
    from instrument_dataset.eval.run_batch import batch_cost

    parsed = [r["output"] for r in rows if r.get("output")]
    mentions = [m for o in parsed for m in o["mentions"]]
    used = _scored(mentions)
    usages = [r["usage"] for r in rows if r.get("usage")]
    mean = lambda values: sum(values) / len(values) if values else 0.0
    return {
        "papers": len(rows), "parsed": len(parsed),
        "mentions_per_paper": round(mean([len(o["mentions"]) for o in parsed]), 2),
        "used_instruments_per_paper": round(len(used) / len(parsed), 2) if parsed else 0.0,
        "used_instrument_vendor_share": round(mean([bool(_value(m.get("vendor_as_written"))) for m in used]), 3),
        "mean_input_tokens": round(mean([sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")) for u in usages])),
        "mean_output_tokens": round(mean([u.get("output_tokens") or 0 for u in usages])),
        "batch_cost_per_paper": mean([batch_cost(model, u) for u in usages]),
    }


def load_run(runs_dir: Path, config: str) -> Dict[str, dict]:
    path = runs_dir / f"{config}.results.jsonl"
    rows = [json.loads(line) for line in path.open()] if path.exists() else []
    return {r["key"]: r for r in rows}


def evaluate(manifest: Path, testset: Path, runs_dir: Path, reference: str, configs: Sequence[str], v0_dir: Optional[Path]) -> dict:
    from instrument_dataset.eval.run_batch import paper_text

    papers = list(csv.DictReader(manifest.open()))
    ref = load_run(runs_dir, reference)
    runs = {c: load_run(runs_dir, c) for c in configs}
    v0 = _v0_mentions(v0_dir, [p["work_id"] for p in papers if p["in_v0"] == "True"]) if v0_dir else {}
    from instrument_dataset.eval.run_batch import CONFIGS

    report: Dict[str, dict] = {}
    for name in [reference] + list(configs):
        report.setdefault(name, {})["profile"] = profile(list(load_run(runs_dir, name).values()), CONFIGS[name]["model"])
    for name in list(configs) + (["v0_gemini"] if v0 else []):
        overall, by_group = Totals(), {}
        for paper in papers:
            reference_output = (ref.get(paper["key"]) or {}).get("output")
            if not reference_output:
                continue
            if name == "v0_gemini":
                if paper["work_id"] not in v0:
                    continue
                candidate = v0[paper["work_id"]]
            else:
                candidate = ((runs[name].get(paper["key"]) or {}).get("output") or {}).get("mentions", [])
            totals = score_paper(candidate, reference_output["mentions"], paper_text(testset, paper["key"], "full"))
            overall.add(totals)
            by_group.setdefault(paper["field_group"], Totals()).add(totals)
        report.setdefault(name, {}).update(overall=overall.summary(), by_field_group={g: t.summary() for g, t in sorted(by_group.items())})
    return report


def _v0_mentions(v0_dir: Path, work_ids: Sequence[str]) -> Dict[str, List[dict]]:
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    table = ds.dataset(v0_dir / "mentions").to_table(filter=pc.field("work_id").isin(list(work_ids)))
    out: Dict[str, List[dict]] = {}
    for row in table.to_pylist():
        out.setdefault(row["work_id"], []).append(row)
    return {w: v0_to_v1_mentions(rows) for w, rows in out.items()}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("instrument_dataset/eval/testset_v1/manifest.csv"))
    parser.add_argument("--testset", type=Path, default=Path("data/testset"))
    parser.add_argument("--runs", type=Path, default=Path("data/testset/runs"))
    parser.add_argument("--reference", default="opus_ref")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--v0", type=Path, help="Tables of the earlier extraction, to score it on the overlapping papers too")
    parser.add_argument("--out", type=Path, default=Path("data/testset/runs/score.json"))
    args = parser.parse_args(argv)
    report = evaluate(args.manifest, args.testset, args.runs, args.reference, args.configs, args.v0)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"{'config':22s} {'papers':>6s} {'prec':>6s} {'recall':>6s} {'f1':>6s} {'vendor_rec':>10s} {'model_rec':>9s} {'vend_halluc':>11s} {'unverified':>10s}")
    for name, r in report.items():
        if "overall" not in r:
            continue
        s = r["overall"]
        print(f"{name:22s} {s['papers']:6d} {s['precision']!s:>6s} {s['recall']!s:>6s} {s['f1']!s:>6s} {s['vendor_recall']!s:>10s} "
              f"{s['model_recall']!s:>9s} {s['vendor_hallucination_rate']!s:>11s} {s['evidence_unverified_rate']!s:>10s}")
    print(f"\n{'config':22s} {'parsed':>7s} {'mentions/p':>10s} {'used inst/p':>11s} {'vendor share':>12s} {'in tok':>7s} {'out tok':>7s} {'$ per paper':>11s}")
    for name, r in report.items():
        if "profile" in r:
            p = r["profile"]
            print(f"{name:22s} {p['parsed']:3d}/{p['papers']:<3d} {p['mentions_per_paper']:10.2f} {p['used_instruments_per_paper']:11.2f} "
                  f"{p['used_instrument_vendor_share']:12.3f} {p['mean_input_tokens']:7d} {p['mean_output_tokens']:7d} {p['batch_cost_per_paper']:11.5f}")


if __name__ == "__main__":
    main()
