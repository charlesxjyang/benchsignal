"""Tests for the pure helpers behind the full-text fetchers."""

from instrument_dataset.fulltext.sources import arxiv_id_from_work, normalize_pmcid, supplementary_hrefs


def test_normalize_pmcid_accepts_openalex_urls_and_plain_ids():
    assert normalize_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/6192345") == "PMC6192345"
    assert normalize_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6192345/") == "PMC6192345"
    assert normalize_pmcid("pmc6192345") == "PMC6192345"
    assert normalize_pmcid(None) is None


def test_arxiv_id_from_work_reads_any_arxiv_location():
    work = {"locations": [
        {"landing_page_url": "https://doi.org/10.1103/PhysRevB.1", "source": {"id": "https://openalex.org/S1"}},
        {"landing_page_url": "http://arxiv.org/abs/2101.00001v2", "pdf_url": "https://arxiv.org/pdf/2101.00001"},
    ]}
    assert arxiv_id_from_work(work) == "2101.00001v2"
    old_style = {"locations": [{"landing_page_url": "https://arxiv.org/abs/cond-mat/0601001"}]}
    assert arxiv_id_from_work(old_style) == "cond-mat/0601001"
    assert arxiv_id_from_work({"locations": [{"landing_page_url": "https://example.org"}]}) is None


def test_supplementary_hrefs_parses_jats_supplementary_material():
    xml = b"""<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>
      <supplementary-material id="s1"><media xlink:href="pone.0001.s001.pdf"/></supplementary-material>
      <supplementary-material id="s2" xlink:href="data_S2.docx"/>
      <fig><graphic xlink:href="fig1.jpg"/></fig>
    </body></article>"""
    assert supplementary_hrefs(xml) == ["pone.0001.s001.pdf", "data_S2.docx"]


def test_supplementary_hrefs_tolerates_bad_xml():
    assert supplementary_hrefs(b"<not xml") == []


class _FakeS3:
    """Minimal PMC bucket: {key: bytes}; sizes may be overridden to simulate huge files without allocating them."""

    def __init__(self, objects, sizes=None):
        self.objects, self.sizes, self.fetched = objects, sizes or {}, []

    def get_object(self, Bucket, Key):
        from botocore.exceptions import ClientError
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        self.fetched.append(Key)
        import io
        return {"Body": io.BytesIO(self.objects[Key])}

    def head_object(self, Bucket, Key):
        from botocore.exceptions import ClientError
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": self.sizes.get(Key, len(self.objects[Key]))}


def _pmc_objects(si_name="si.docx"):
    import json
    xml = (b'<article xmlns:xlink="http://www.w3.org/1999/xlink"><body><supplementary-material>'
           b'<media xlink:href="' + si_name.encode() + b'"/></supplementary-material></body></article>')
    return {
        "metadata/PMC1.1.json": json.dumps({"pdf_url": "x", "license_code": "CC BY"}).encode(),
        "PMC1.1/PMC1.1.pdf": b"%PDF-1.4 small",
        "PMC1.1/PMC1.1.xml": xml,
        f"PMC1.1/{si_name}": b"docx bytes",
    }


def test_fetch_pmc_skips_oversized_supplementary_without_downloading_it():
    from instrument_dataset.fulltext.sources import PMC_MAX_BYTES, fetch_pmc
    s3 = _FakeS3(_pmc_objects(), sizes={"PMC1.1/si.docx": PMC_MAX_BYTES + 1})
    paper = fetch_pmc(s3, "PMC1")
    assert paper is not None and paper.supplementary == []
    assert paper.skipped_supplementary == ["si.docx"]
    assert "PMC1.1/si.docx" not in s3.fetched


def test_fetch_pmc_keeps_normal_supplementary():
    from instrument_dataset.fulltext.sources import fetch_pmc
    paper = fetch_pmc(_FakeS3(_pmc_objects()), "PMC1")
    assert paper.supplementary == [("si.docx", b"docx bytes")]


def test_fetch_pmc_returns_none_for_oversized_main_pdf():
    from instrument_dataset.fulltext.sources import PMC_MAX_BYTES, fetch_pmc
    s3 = _FakeS3(_pmc_objects(), sizes={"PMC1.1/PMC1.1.pdf": PMC_MAX_BYTES + 1})
    assert fetch_pmc(s3, "PMC1") is None
