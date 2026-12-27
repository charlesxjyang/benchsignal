"""Number formats, LaTeX tables and the check on stated conclusions."""

import pytest

from paper.analysis.build import Numbers, check_claims, esc, share, table


def test_numbers_format():
    n = Numbers()
    n.int("a", 1234.6); n.pct("b", 0.1234); n.dec("c", 2.345, 1); n.mil("d", 8_630_818); n.thousands("e", 2_423.4)
    assert dict(n) == {"a": "1,235", "b": "12.3\\%", "c": "2.3", "d": "8.63", "e": "2,000"}


def test_numbers_rejects_names_latex_cannot_use(tmp_path):
    n = Numbers()
    n.int("rate2", 1)
    with pytest.raises(AssertionError):
        n.write(tmp_path / "x.tex")


def test_escape_and_small_shares():
    assert esc("R&D 5%") == "R\\&D 5\\%"
    assert share(0.4951) == "50" and share(0.004) == "$<$1"


def test_table_ends_every_row_but_not_rules(tmp_path):
    table(tmp_path / "t.tex", "ll", "a & b", ["\\quad x & 1", "\\midrule", "y & 2"])
    s = (tmp_path / "t.tex").read_text()
    assert "\\quad x & 1 \\\\" in s and "\\midrule\ny & 2 \\\\" in s and "\\midrule \\\\" not in s


def test_build_stops_when_a_stated_conclusion_no_longer_holds():
    check_claims({"a": True})
    with pytest.raises(SystemExit, match="US leads"):
        check_claims({"a": True, "US leads": False})
