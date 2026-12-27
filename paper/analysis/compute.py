"""Every analysis in the paper, as functions of the two prepared tables. No formatting here (see build.py)."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from paper.analysis.definitions import market_region
from paper.analysis.prepare import EXCLUDED, connect
from paper.analysis.stats import hhi, log_rr_ci, mix_adjusted_share, standardised_rr, weighted_rr, wilson

HAIKU, LUNA = "claude-haiku-5-5", "gpt-6-luna"
PRODUCT_NAMED = ("bioanalyzer", "extracellular flux analyzer")  # classes that are one company's product name
COMPUTING = ("GPU", "computer", "workstation", "server", "microcontroller", "smartphone", "tablet", "tablet computer", "laptop", "CPU",
             "single-board computer", "desktop computer", "personal computer", "laptop computer", "high-performance computing cluster")
FIRST_LUNA, FIRST_TOPUP = 68, 96  # Haiku read shards 0-67 and Luna 68-95; every later shard holds late-indexed works, all read by Luna
MIN_CLASS = 1000       # vendor-naming papers a class needs before its concentration is reported
HOME_MIN, HOME_SHARE = 20, 0.4
LIFE_SCIENCES = ("Medicine", "Biochemistry, Genetics and Molecular Biology", "Immunology and Microbiology", "Neuroscience", "Veterinary",
                 "Pharmacology, Toxicology and Pharmaceutics", "Dentistry", "Agricultural and Biological Sciences")  # OpenAlex's Life and Health domains


def add_split(con: duckdb.DuckDBPyConnection) -> None:
    """Tables ps, us, pcs and cvs: only papers whose extractor was set by the shard number, which is unrelated to their content.
    That leaves out the top-up and the papers Haiku refused, which Luna read later."""
    con.execute(f"""create table ps as select * from p where (shard < {FIRST_LUNA} and extractor = '{HAIKU}')
                    or (shard >= {FIRST_LUNA} and shard < {FIRST_TOPUP} and extractor = '{LUNA}')""")
    for name in ("u", "pc", "cv"):
        con.execute(f"create table {name}s as select * from {name} where work_id in (select work_id from ps)")


class Tables:
    def __init__(self, data: Path, cache: Path):
        self.raw = connect(data)
        self.con = duckdb.connect()
        self.con.execute("SET enable_progress_bar=false")
        self.con.execute(f"create table p as select * from '{cache}/papers.parquet'")
        self.con.execute(f"create table u as select * from '{cache}/used.parquet'")
        # one row per paper x class x vendor, instruments only
        self.con.execute("""create table cv as select distinct u.work_id, u.c, u.vendor, u.extractor, p.fc, p.field
                            from u join p using (work_id) where u.kind='instrument' and u.vendor is not null and u.c is not null""")
        self.con.execute("""create table pc as select distinct work_id, c, extractor from u where kind='instrument' and c is not null""")
        add_split(self.con)

    def q(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()

    def one(self, sql: str):
        return self.con.execute(sql).fetchall()[0][0]


def corpus(t: Tables) -> dict:
    ex = "', '".join(EXCLUDED)
    r = t.raw.execute(f"""select count(*) listed, count(*) filter (acquired) fulltext, count(*) filter (acquisition_error='http_403') e403,
        count(*) filter (acquisition_error='robots_disallowed') robots, count(*) filter (acquisition_error='not_a_pdf') notpdf
        from w0 where field not in ('{ex}')""").df().iloc[0]
    haiku = t.raw.execute(f"""select count(*) n, count(*) filter (status='refusal') refused, count(*) filter (model='{LUNA}') redone
        from p0 where cast(shard as int) < {FIRST_LUNA}""").df().iloc[0]
    m = t.raw.execute("""select count(*) n, avg(evidence_verified::int) ev, sum(len(merged_mention_indexes)-1) merged,
        count(*) filter (entity_kind='software') software, count(*) filter (entity_kind='consumable_or_kit') kits,
        count(*) filter (entity_kind='facility_or_service') facilities from m0""").df().iloc[0]
    u = t.q("""select count(*) n, count(vw) named, count(vendor) mapped, count(md) model, count(distinct vw) spellings, count(distinct vendor) vendors,
        count(distinct t) types, count(distinct c) classes, avg(ev::int) ev, count(*) filter (kind='instrument') instruments from u""").iloc[0]
    p = t.q("""select count(*) n, count(*) filter (nu>0) withinst, avg((fc is null)::int) nocountry, min(publication_date) dmin,
        avg(nu) used, count(distinct fc) countries from p""").iloc[0]
    pv = t.one("select count(distinct work_id) from u where vendor is not null")
    return {"listed": r.listed, "fulltext": r.fulltext, "e403": r.e403, "robots": r.robots, "notpdf": r.notpdf,
            "papers": p.n, "withinst": p.withinst, "nocountry": p.nocountry, "usedperpaper": p.used, "countries": p.countries,
            "refusals": haiku.refused + haiku.redone, "redone": haiku.redone, "notredone": haiku.refused, "haikupapers_all": haiku.n,
            "mentions": m.n, "ev_all": m.ev, "merged": m.merged, "software": m.software, "kits": m.kits, "facilities": m.facilities,
            "used": u.n, "instruments": u.instruments, "named": u.named / u.n, "model": u.model / u.n, "spellings": u.spellings,
            "vendors": u.vendors, "types": u.types, "classes": u.classes, "ev_used": u.ev, "papers_vendor": pv}


def listings(t: Tables) -> pd.DataFrame:
    """The first listing and the top-up ("second"): share of works with full text, and share of extracted papers without a country."""
    ex = "', '".join(EXCLUDED)
    side = f"case when cast(shard as int) < {FIRST_TOPUP} then 'first' else 'second' end"
    a = t.raw.execute(f"select {side} listing, avg(acquired::int) ft from w0 where field not in ('{ex}') group by 1").df().set_index("listing")
    return a.join(t.q(f"select {side} listing, count(*) papers, avg((fc is null)::int) nocountry from p group by 1").set_index("listing"))


def by_field(t: Tables) -> pd.DataFrame:
    return t.q("""with v as (select work_id, avg((vendor is not null)::int) nv, count(*) k from u group by 1)
        select field, count(*) papers, avg((nu>0)::int) any_used, avg(nu) used, sum(nv*k)/sum(k) named
        from p left join v using (work_id) group by 1 order by 2 desc""")


def used_by_field_and_extractor(t: Tables, min_field: int = 5000) -> pd.DataFrame:
    return t.q(f"""select field, extractor, avg(nu) used from p where field in (select field from p group by 1 having count(*) >= {min_field})
        group by 1,2""").pivot(index="field", columns="extractor", values="used")


def by_country(t: Tables) -> pd.DataFrame:
    ex = "', '".join(EXCLUDED)
    acq = t.raw.execute(f"select first_author_country fc, count(*) listed, avg(acquired::int) ft from w0 where field not in ('{ex}') group by 1").df()
    d = t.q("""with v as (select work_id, avg((vendor is not null)::int) nv, count(*) k from u group by 1)
        select fc, count(*) papers, avg((nu>0)::int) any_used, avg(nu) used, sum(nv*k)/sum(k) named from p left join v using (work_id) group by 1""")
    return d.merge(acq, on="fc", how="left").sort_values("papers", ascending=False)


def simple_counts(t: Tables, col: str) -> pd.DataFrame:
    return t.q(f"select {col} k, count(*) papers, count(*)*1.0/sum(count(*)) over () share, avg(nu) used from p group by 1 order by 2 desc")


# ------------------------------------------------------------------ extractor effect

def extractor_balance(t: Tables) -> pd.DataFrame:
    return t.q("""with v as (select work_id, count(vendor) nv, count(*) k from us group by 1)
        select extractor, count(*) papers, avg(nu) used, avg((nu>0)::int) any_used, avg(coalesce(nv,0)) named_items, sum(nv)*1.0/sum(k) named,
        avg((fc='CN')::int) cn, avg((fc='US')::int) us, avg((source='pmc')::int) pmc, avg((field='Medicine')::int) medicine,
        avg((document_type='review')::int) review from ps left join v using (work_id) group by 1 order by 1""")


def luna_share(t: Tables, col: str, min_papers: int = 5000) -> pd.Series:
    """Share of each group's papers that Luna read. Groups differ because the top-up, all read by Luna, is spread unevenly."""
    return t.q(f"select {col} k, avg((extractor='{LUNA}')::int) s from p where {col} is not null group by 1 having count(*) >= {min_papers}").set_index("k").s


def extractor_prevalence(t: Tables, top: int = 30) -> pd.DataFrame:
    n = t.q("select extractor, count(*) n from ps group by 1").set_index("extractor").n
    f = "count(distinct work_id) filter (extractor='{}')"
    a = t.q(f"select c, {f.format(HAIKU)} h, {f.format(LUNA)} l from pcs group by 1 order by count(*) desc limit {top}").set_index("c")
    v = t.q(f"select c, {f.format(HAIKU)} vh, {f.format(LUNA)} vl from cvs group by 1").set_index("c")
    d = a.join(v)
    k = n[HAIKU] / n[LUNA]
    d["ratio_all"], d["ratio_named"] = d.l / d.h * k, d.vl / d.vh * k
    return d.reset_index()


def extractor_shares(t: Tables, min_n: int = 500, min_share: float = 0.05) -> pd.DataFrame:
    """Vendor share within a class under each extractor, for vendors above min_share in classes with min_n papers each."""
    d = t.q("select c, vendor, extractor, count(*) k from cvs group by 1,2,3")
    n = t.q("select c, extractor, count(distinct work_id) n from cvs group by 1,2").pivot(index="c", columns="extractor", values="n")
    n = n[(n[HAIKU] >= min_n) & (n[LUNA] >= min_n)]
    w = d[d.c.isin(n.index)].pivot_table(index=["c", "vendor"], columns="extractor", values="k", fill_value=0).reset_index()
    w["nh"], w["nl"] = w.c.map(n[HAIKU]), w.c.map(n[LUNA])
    w["h"], w["l"] = w[HAIKU] / w.nh, w[LUNA] / w.nl
    pool = (w[HAIKU] + w[LUNA]) / (w.nh + w.nl)
    w = w[pool >= min_share].copy()
    pool = pool[w.index]
    w["diff"] = w.l - w.h
    w["z"] = w["diff"] / np.sqrt(pool * (1 - pool) * (1 / w.nh + 1 / w.nl))
    return w


# ------------------------------------------------------------------ what gets used, and who makes it

def class_by_field(t: Tables, n_class: int = 20, min_field: int = 5000) -> pd.DataFrame:
    top = t.q(f"select c, count(*) n from pc where c not in ('microscope') group by 1 order by 2 desc limit {n_class}")
    d = t.q("select p.field, pc.c, count(*) k from pc join p using (work_id) group by 1,2")
    n = t.q("select field, count(*) n from p group by 1").set_index("field").n
    n = n[n >= min_field].sort_values(ascending=False)
    d = d[d.c.isin(top.c) & d.field.isin(n.index)]
    m = d.pivot(index="c", columns="field", values="k").fillna(0).loc[top.c, n.index]
    return m / n


def concentration(t: Tables, extractor: str = None) -> pd.DataFrame:
    where = f"where extractor = '{extractor}'" if extractor else ""
    d = t.q(f"select c, vendor, count(*) k from cv {where} group by 1,2")
    n = t.q(f"select c, count(distinct work_id) n from cv {where} group by 1").set_index("c").n
    n = n[(n >= MIN_CLASS) & ~n.index.isin(PRODUCT_NAMED + COMPUTING)]
    rows = []
    for c, g in d[d.c.isin(n.index)].groupby("c"):
        g = g.sort_values(["k", "vendor"], ascending=[False, True])  # name breaks ties, so rebuilds are identical
        r = {"c": c, "n": n[c], "hhi": hhi(g.k), "vendors": len(g)}
        for i in range(3):
            r[f"v{i+1}"], r[f"s{i+1}"] = g.vendor.iloc[i], g.k.iloc[i] / n[c]
        rows.append(r)
    return pd.DataFrame(rows).sort_values("hhi", ascending=False).reset_index(drop=True)


def class_hhi(t: Tables, c: str, country: str) -> float:
    """Concentration of one class among papers with a first author in one country."""
    return hhi(t.q(f"select count(*) k from cv where c = '{c}' and fc = '{country}' group by vendor").k)


# ------------------------------------------------------------------ cryo-EM

def cryo_papers(t: Tables) -> pd.DataFrame:
    return t.q("""select p.*, x.work_id is not null cryo, coalesce(x.k, false) krios from p
        left join (select work_id, bool_or(krios) k from u where em='cryo-EM' group by 1) x using (work_id)""")


def biomedical(cp: pd.DataFrame) -> pd.DataFrame:
    """Only papers in OpenAlex's life and health science fields, so counts and rates share one denominator."""
    return cp[cp.field.isin(LIFE_SCIENCES)]


def biomedical_coverage(t: Tables) -> pd.Series:
    """Share of listed life and health science works with full text, by first author's country."""
    return t.raw.execute(f"""select first_author_country fc, avg(acquired::int) ft from w0
        where field in {LIFE_SCIENCES} group by 1""").df().set_index("fc").ft


def cryo_by_country(cp: pd.DataFrame, top: int = 12) -> pd.DataFrame:
    d = cp.groupby("fc").agg(papers=("work_id", "size"), cryo=("cryo", "sum"), krios=("krios", "sum")).reset_index()
    d["rate"] = 1e4 * d.cryo / d.papers
    d[["lo", "hi"]] = [[1e4 * x for x in wilson(k, n)] for k, n in zip(d.cryo, d.papers)]
    return d.sort_values("cryo", ascending=False).head(top)


def cryo_by_area(cp: pd.DataFrame, countries: list) -> pd.DataFrame:
    """Cryo-EM papers and all papers in the life and health sciences and in every other field."""
    d = cp[cp.fc.isin(countries)]
    area = np.where(d.field.isin(LIFE_SCIENCES), "life", "other")
    g = d.groupby([area, d.fc]).cryo.agg(cryo="sum", papers="size")
    g = g.reindex(pd.MultiIndex.from_product([["life", "other"], countries]), fill_value=0)
    g["rate"] = 1e4 * g.cryo / g.papers
    return g


def cryo_battery(t: Tables, country: str) -> int:
    """Cryo-EM papers outside the life sciences whose OpenAlex topic is about batteries."""
    ids = t.q(f"select distinct work_id from u join p using (work_id) where em='cryo-EM' and fc='{country}' and field not in {LIFE_SCIENCES}").work_id
    topics = t.raw.execute("select topic from p0 where work_id in (select unnest(?))", [ids.tolist()]).df().topic
    return int(topics.str.contains("batter", case=False, na=False).sum())


def cryo_ratio(cp: pd.DataFrame, a: str = "US", b: str = "CN") -> pd.DataFrame:
    """Rate of cryo-EM papers in country a over country b, under different ways of counting."""
    f = cp[cp.fc.isin([a, b])]
    rows = []

    def crude(label, d, event="cryo"):
        g = d.groupby("fc")[event].agg(["sum", "size"])
        rows.append((label, g.loc[a, "sum"], g.loc[b, "sum"], *log_rr_ci(g.loc[a, "sum"], g.loc[a, "size"], g.loc[b, "sum"], g.loc[b, "size"])))

    crude("First author (main)", f)
    countries = cp.countries.map(lambda x: list(x) if x is not None else [])
    ina, inb = countries.map(lambda x: a in x), countries.map(lambda x: b in x)
    rows.append(("Any author", cp[ina].cryo.sum(), cp[inb].cryo.sum(),
                 *log_rr_ci(cp[ina].cryo.sum(), ina.sum(), cp[inb].cryo.sum(), inb.sum())))
    w = 1 / countries.map(len).replace(0, np.nan)
    wa, wb = w[ina & cp.cryo], w[inb & cp.cryo]
    rows.append(("Fractional by country", wa.sum(), wb.sum(), *weighted_rr(wa, w[ina].sum(), wb, w[inb].sum())))
    single = countries.map(len) == 1
    crude("Single-country papers", f[single[f.index]])
    crude("Titan Krios named", f, "krios")
    crude("Biochemistry and genetics only", f[f.field.str.startswith("Biochem")])
    crude("PubMed Central full text", f[f.source == "pmc"])
    crude("Extractor: Haiku", f[f.extractor == HAIKU])
    crude("Extractor: Luna", f[f.extractor == LUNA])
    s = f.assign(a=f.fc == a).groupby(["field", "source", "a"]).cryo.agg(["sum", "size"]).unstack("a", fill_value=0)
    st = pd.DataFrame({"k1": s[("sum", True)], "n1": s[("size", True)], "k0": s[("sum", False)], "n0": s[("size", False)]})
    rows.append(("Standardized by field and source", np.nan, np.nan, *standardised_rr(st)))
    return pd.DataFrame(rows, columns=["how", "ka", "kb", "rr", "lo", "hi"])


# ------------------------------------------------------------------ vendor choice by country

def class_vendor_by_group(t: Tables, c: str, vendors: dict) -> pd.DataFrame:
    d = t.q(f"select work_id, vendor, fc from cv where c = '{c}'")
    rows = []
    for g, x in [("CN", d[d.fc == "CN"]), ("US", d[d.fc == "US"]), ("elsewhere", d[d.fc.notna() & ~d.fc.isin(["CN", "US"])])]:
        n = x.work_id.nunique()
        for name, vs in vendors.items():
            k = x[x.vendor.isin(vs)].work_id.nunique()
            rows.append({"group": g, "vendor": name, "k": k, "n": n, "share": k / n})
    return pd.DataFrame(rows)


def vendor_home(t: Tables) -> pd.Series:
    """The country most often printed next to a vendor's name."""
    d = t.q("select vendor, lc, count(*) k from u where vendor is not null and lc is not null group by 1,2")
    tot = d.groupby("vendor").k.sum()
    top = d.sort_values(["k", "lc"], ascending=[False, True]).drop_duplicates("vendor").set_index("vendor")
    ok = (tot[top.index] >= HOME_MIN) & (top.k / tot[top.index] >= HOME_SHARE)
    return top[ok].lc


def home_preference(t: Tables, home: pd.Series, countries: list, extractor: str = None) -> pd.DataFrame:
    """Share of a country's vendor mentions that go to domestic vendors, there and elsewhere (paper x class x vendor)."""
    d = t.q("select c, vendor, fc from cv where fc is not null" + (f" and extractor = '{extractor}'" if extractor else ""))
    d["hq"] = d.vendor.map(home)
    cover = d.hq.notna().mean()
    d = d[d.hq.notna()]
    rows = []
    for x in countries:
        d["dom"] = d.hq == x
        g = d.groupby([d.fc == x, "c"]).dom.agg(["sum", "size"]).rename(columns={"sum": "k", "size": "n"})
        h, a = g.loc[True].reset_index(), g.loc[False].reset_index()
        adj_home, expected = mix_adjusted_share(h, a)
        top = d[(d.fc == x) & d.dom].vendor.value_counts().head(3).index.tolist()
        rows.append({"country": x, "n": int(h.n.sum()), "home": h.k.sum() / h.n.sum(), "away": a.k.sum() / a.n.sum(),
                     "adj_home": adj_home, "expected": expected, "multiple": adj_home / expected, "top": top})
    out = pd.DataFrame(rows)
    out.attrs["cover"] = cover
    return out


def vendor_choices(t: Tables, home: pd.Series, classes: list = None) -> pd.DataFrame:
    """One row per paper x class x vendor with the author's country and the vendor's home; rows missing either are left out."""
    where = "" if classes is None else " and c in ('" + "','".join(classes) + "')"
    d = t.q(f"select work_id, c, vendor, extractor, field, fc from cv where fc is not null{where}")
    d["home"] = d.vendor.map(home)
    return d[d.home.notna()]


def abroad(d: pd.DataFrame) -> pd.DataFrame:
    """Vendor choices in Asia-Pacific and EMEA by authors outside Japan, so that neither the US nor Japan is anyone's home country."""
    d = d.assign(region=d.fc.map(market_region))
    return d[d.region.isin(["APAC", "EMEA"]) & (d.fc != "JP")]


def maker_split(d: pd.DataFrame) -> pd.DataFrame:
    """By region: share of vendor mentions going to US, Japanese and other makers, and Japan's share of the first two ("jp_vs_us")."""
    k = pd.crosstab(d.region, d.home.where(d.home.isin(["US", "JP"]), "other")).reindex(columns=["US", "JP", "other"], fill_value=0)
    out = k.div(k.sum(axis=1), axis=0)
    out["jp_vs_us"] = k.JP / (k.JP + k.US)
    return out


def split_variants(d: pd.DataFrame, n_fields: int = 5) -> dict:
    """maker_split under each extractor, within the main fields, and leaving out each of the five largest countries in turn."""
    out = {"haiku": d[d.extractor == HAIKU], "luna": d[d.extractor == LUNA]}
    out.update({f: d[d.field == f] for f in d.field.value_counts().index[:n_fields]})
    out.update({f"without {c}": d[d.fc != c] for c in d.fc.value_counts().index[:5]})
    return {k: maker_split(v) for k, v in out.items()}


def us_japan_classes(d: pd.DataFrame, min_region: int = 100, min_share: float = 0.1) -> pd.DataFrame:
    """Every class where US and Japanese makers each get at least min_share of mentions: is Japan's share higher in APAC than in EMEA?"""
    rows = []
    for c, x in d[~d.c.isin(PRODUCT_NAMED + COMPUTING)].groupby("c"):
        size = x.region.value_counts()
        if min(size.get("APAC", 0), size.get("EMEA", 0)) < min_region or min((x.home == h).mean() for h in ("US", "JP")) < min_share:
            continue
        r = maker_split(x).jp_vs_us
        rows.append({"c": c, "n": len(x), "APAC": r["APAC"], "EMEA": r["EMEA"], "split": r["APAC"] > r["EMEA"]})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def top_vendors(t: Tables, n: int = 15) -> pd.DataFrame:
    return t.q(f"""select vendor, count(distinct work_id) papers, count(distinct work_id)*1.0/(select count(distinct work_id) from cv) share,
        count(distinct c) filter (k >= 20) classes from (select *, count(*) over (partition by vendor, c) k from cv) group by 1 order by 2 desc limit {n}""")


def articles_in_years(by_year: dict, first: int, last: int) -> int:
    return sum(n for year, n in by_year.items() if first <= int(year) <= last)


def costs(t: Tables) -> pd.DataFrame:
    return t.raw.execute("""select model, sum(batch_cost_usd) usd, count(*) n, avg(input_tokens) tin, avg(output_tokens) tout
        from p0 where status='ok' group by 1""").df().set_index("model")


def failures(t: Tables, top: int = 8) -> pd.DataFrame:
    ex = "', '".join(EXCLUDED)
    return t.raw.execute(f"""select acquisition_error e, count(*) n, count(*)*1.0/sum(count(*)) over () share from w0
        where not acquired and field not in ('{ex}') group by 1 order by 2 desc limit {top}""").df()


def evaluation(path: Path) -> dict:
    return json.loads(path.read_text())
