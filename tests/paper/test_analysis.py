"""Definitions and statistics behind the numbers in paper/main.tex."""
import math

import duckdb
import pandas as pd
import pytest

from paper.analysis.compute import (HAIKU, LUNA, abroad, add_split, articles_in_years, biomedical, cryo_by_area, cryo_by_country, home_share, home_share_by_class,
                                    maker_split,
                                    us_japan_classes, vendor_reach)
from paper.analysis.definitions import address_country, is_cryo_em, is_krios, market_region, tem_kind
from paper.analysis.prepare import connect
from paper.analysis.stats import hhi, log_rr_ci, share_table, standardised_rr, weighted_rr, wilson


@pytest.mark.parametrize("itype,technique,model", [
    ("cryo-electron microscope", None, None),
    ("cryogenic transmission electron microscope", None, None),
    ("transmission electron microscope", "cryo-EM", None),
    ("transmission electron microscope", "cryo-electron tomography", "Tecnai F20"),
    ("transmission electron microscope", None, "Titan Krios G3i"),
    ("electron microscope", None, "Glacios"),
    ("transmission electron microscope", None, "CRYO ARM 300"),
    ("microscope", "single-particle analysis", "Talos Arctica"),
])
def test_cryo_em_positive(itype, technique, model):
    assert is_cryo_em(itype, technique, model)


@pytest.mark.parametrize("itype,technique,model", [
    ("cryoablation system", None, None),                       # "...system" ends in "em"
    ("cryotherapy system", None, None),
    ("transmission electron microscope", "HRTEM", "JEM-2100F"),
    ("cryo-scanning electron microscope", "cryo-SEM", None),
    ("scanning electron microscope", "cryo-SEM", "Quattro"),
    ("plunge freezer", "cryo-EM", "Vitrobot Mark IV"),
    ("direct electron detector", "cryo-EM", "K3"),
    ("chiller", None, "Arctic A25"),
    ("focused ion beam scanning electron microscope", "cryo-FIB", "Aquilos 2"),
    ("cryostat", None, None),
    ("cryo-electron microscope", "cryo-EM", "Vitrobot Mark IV"),  # the plunge freezer, not the microscope
    (None, None, None),
])
def test_cryo_em_negative(itype, technique, model):
    assert not is_cryo_em(itype, technique, model)


def test_krios():
    assert is_krios("Titan Krios G4") and is_krios("KRIOS") and not is_krios("Glacios") and not is_krios(None)


@pytest.mark.parametrize("itype,technique,model,kind", [
    ("transmission electron microscope", None, "JEM-1400", "TEM"),
    ("high-resolution transmission electron microscope", None, None, "TEM"),
    ("scanning transmission electron microscope", None, None, "STEM"),
    ("transmission electron microscope", "cryo-EM", None, "cryo-EM"),
    ("scanning electron microscope", None, None, None),
    ("cryo-electron microscope", None, None, "cryo-EM"),
    ("transmission electron microscope camera", None, None, None),
])
def test_tem_kind(itype, technique, model, kind):
    assert tem_kind(itype, technique, model) == kind


@pytest.mark.parametrize("text,code", [
    ("Billerica, MA, USA", "US"), ("Hercules, CA", "US"), ("Tokyo, Japan", "JP"), ("Shanghai, P.R. China", "CN"),
    ("Karlsruhe, Germany", "DE"), ("Kyoto", None), (None, None), ("", None),
])
def test_address_country(text, code):
    assert address_country(text) == code


def test_wilson_matches_known_value():
    lo, hi = wilson(10, 100)
    assert lo == pytest.approx(0.0552, abs=1e-3) and hi == pytest.approx(0.1744, abs=1e-3)
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_hhi():
    assert hhi([1]) == pytest.approx(10000)
    assert hhi([1, 1, 1, 1]) == pytest.approx(2500)


def test_log_rr_ci():
    rr, lo, hi = log_rr_ci(20, 1000, 10, 1000)
    assert rr == pytest.approx(2.0) and lo < 2 < hi and lo == pytest.approx(0.94, abs=0.01)


def test_weighted_rr_equals_counts_when_weights_are_one():
    a = weighted_rr([1] * 20, 1000, [1] * 10, 1000)
    assert a[0] == pytest.approx(2.0) and a[1] == pytest.approx(math.exp(math.log(2) - 1.96 * math.sqrt(1 / 20 + 1 / 10)))


def test_standardised_rr_removes_a_composition_effect():
    # identical stratum rates, different mixes: crude ratio is far from 1, the standardised one is 1
    df = pd.DataFrame({"s": ["a", "b"], "k1": [90, 1], "n1": [900, 100], "k0": [10, 9], "n0": [100, 900]})
    assert (91 / 1000) / (19 / 1000) > 4
    rr, lo, hi = standardised_rr(df)
    assert rr == pytest.approx(1.0) and lo < 1 < hi


def test_share_table_counts_papers_once_per_vendor():
    df = pd.DataFrame({"work_id": ["1", "1", "1", "2", "3"], "vendor": ["A", "A", "B", "A", None]})
    t = share_table(df)
    assert t.loc["A", "papers"] == 2 and t.loc["B", "papers"] == 1
    assert t.loc["A", "share"] == pytest.approx(1.0) and t.loc["B", "share"] == pytest.approx(0.5)  # of 2 vendor-named papers


@pytest.mark.parametrize("country,region", [("US", "Americas"), ("BR", "Americas"), ("DE", "EMEA"), ("TR", "EMEA"), ("ZA", "EMEA"), ("RU", "EMEA"),
                                            ("JP", "APAC"), ("CN", "APAC"), ("IN", "APAC"), ("AU", "APAC"), (None, None), (float("nan"), None)])
def test_region(country, region):
    assert market_region(country) == region


def test_maker_split_is_measured_where_neither_maker_is_at_home():
    d = pd.DataFrame({"fc": ["JP", "US", "CN", "CN", "IN", "IN", "DE", "DE"], "home": ["JP", "US", "JP", "US", "JP", "CN", "US", "DE"]})
    r = maker_split(abroad(d))
    assert list(r.index) == ["APAC", "EMEA"]
    assert r.loc["APAC", ["US", "JP", "other"]].tolist() == [0.25, 0.5, 0.25] and r.jp_vs_us["APAC"] == pytest.approx(2 / 3)
    assert r.loc["EMEA", ["US", "JP", "other"]].tolist() == [0.5, 0.0, 0.5] and r.jp_vs_us["EMEA"] == 0


def test_us_japan_classes_needs_both_makers_and_enough_mentions():
    rows = [(c, fc, h) for c, mix in {"both": {"CN": "JJU", "DE": "JUU"}, "us only": {"CN": "UUU", "DE": "UUU"}, "rare": {"CN": "J", "DE": "U"}}.items()
            for fc, hs in mix.items() for h in hs]
    d = pd.DataFrame(rows, columns=["c", "fc", "home"]).replace({"home": {"J": "JP", "U": "US"}})
    r = us_japan_classes(abroad(d), min_region=3)
    assert r.c.tolist() == ["both"] and r.split.tolist() == [True]


def test_cryo_by_area_uses_each_areas_own_papers_as_denominator():
    d = pd.DataFrame({"fc": ["US", "US", "CN", "CN", "CN", "DE"], "cryo": [True, False, True, True, False, True],
                      "field": ["Medicine", "Medicine", "Engineering", "Engineering", "Medicine", "Medicine"]})
    r = cryo_by_area(d, ["US", "CN"])
    assert (r.loc[("life", "US"), "cryo"], r.loc[("life", "US"), "papers"]) == (1, 2)
    assert (r.loc[("other", "CN"), "cryo"], r.loc[("other", "CN"), "papers"]) == (2, 2)
    assert r.loc[("life", "CN"), "cryo"] == 0 and r.loc[("life", "US"), "rate"] == 5000


def test_biomedical_cryo_counts_and_rates_leave_other_fields_out_of_both():
    d = pd.DataFrame({"work_id": range(5), "fc": ["US"] * 5, "cryo": [True, False, True, False, False], "krios": [False] * 5,
                      "field": ["Medicine", "Neuroscience", "Materials Science", "Engineering", "Chemistry"]})
    r = cryo_by_country(biomedical(d)).iloc[0]
    assert (r.cryo, r.papers, r.rate) == (1, 2, 5000)


def test_articles_in_years_includes_both_ends():
    assert articles_in_years({"2019": 1, "2020": 10, "2025": 100, "2026": 1000}, 2020, 2026) == 1110


def test_split_keeps_only_papers_whose_extractor_was_set_by_the_shard():
    con = duckdb.connect()
    p = pd.DataFrame([("a", 0, HAIKU, "first"), ("b", 67, HAIKU, "first"), ("refused", 5, LUNA, "first"), ("c", 68, LUNA, "first"),
                      ("d", 95, LUNA, "first"), ("top-up", 96, LUNA, "second"), ("other year", 70, LUNA, "december")],
                     columns=["work_id", "shard", "extractor", "draw"])
    con.register("p", p)
    for name in ("u", "pc", "cv"):
        con.execute(f"create view {name} as select work_id, extractor from p")
    add_split(con)
    for name in ("ps", "us", "pcs", "cvs"):
        assert {r[0] for r in con.execute(f"select work_id from {name}").fetchall()} == {"a", "b", "c", "d"}


def test_connect_reads_every_year_and_labels_the_draw(tmp_path):
    for year, shard, work in [(2026, 0, "first"), (2026, 96, "second"), (2025, 0, "december")]:
        for top, name in [("data", "mentions"), ("data", "papers"), ("raw", "works")]:
            d = tmp_path / top / str(year) / f"shard={shard:04d}"
            d.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"work_id": [work]}).to_parquet(d / f"{name}.parquet")
    con = connect(tmp_path)
    for view in ("m0", "p0", "w0"):
        assert sorted(con.execute(f"select work_id, draw from {view}").fetchall()) == [(x, x) for x in ("december", "first", "second")]


def test_home_share_compares_each_countrys_vendors_at_home_and_worldwide():
    rows = [("JP", "JP")] * 90 + [("JP", "US")] * 10 + [("US", "JP")] * 30 + [("US", "US")] * 70 + [("FR", "FR")] * 9 + [("FR", "US")] * 91
    d = pd.DataFrame(rows, columns=["fc", "home"])
    r = home_share(d, min_world=50, min_home=100)
    assert r.index.tolist() == ["US", "JP"]  # French vendors have too few mentions
    assert (r.world["JP"], r.home["JP"], r.ratio["JP"]) == (pytest.approx(0.4), pytest.approx(0.9), pytest.approx(2.25))
    assert r.lo["JP"] < 0.9 < r.hi["JP"]


def test_home_share_leaves_out_countries_with_few_papers():
    d = pd.DataFrame([("JP", "JP")] * 100 + [("JP", "CH")] * 60 + [("CH", "CH")] * 20, columns=["fc", "home"])
    assert home_share(d).index.tolist() == ["JP"]


def test_vendor_reach_gives_shares_by_author_country_in_the_order_asked():
    d = pd.DataFrame({"fc": ["JP", "JP", "US", "US", "US", "US", "FR"], "home": ["JP", "US", "US", "US", "US", "JP", "DE"]})
    r = vendor_reach(d, ["US", "JP"])
    assert r.index.tolist() == ["US", "JP"] and r.JP.tolist() == [0.25, 0.5] and r.US.tolist() == [0.75, 0.5]


def test_home_share_by_class_measures_the_spread_of_vendor_countries_and_skips_small_classes():
    def rows(c, n, pairs):
        return [(c, fc, home) for fc, home in pairs for _ in range(n)]
    even = rows("even", 100, [("JP", "JP"), ("US", "US")])
    one_sided = rows("one-sided", 50, [("JP", "JP"), ("JP", "US"), ("US", "US"), ("US", "US")])
    d = pd.DataFrame(even + one_sided + rows("small", 10, [("JP", "JP"), ("US", "US")]), columns=["c", "fc", "home"])
    spread = home_share_by_class(d, min_class=200).groupby("c").spread.first()
    assert spread.to_dict() == {"even": pytest.approx(5000), "one-sided": pytest.approx(75**2 + 25**2)}
