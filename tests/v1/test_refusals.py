from instrument_dataset.v1.refusals import refused_work_ids, replace_rows


def paper(wid, status="ok", model="claude-haiku-5-5", n=0):
    return {"work_id": wid, "key": wid, "status": status, "model": model, "n_mentions": n}


def mention(wid, i, model=None):
    row = {"work_id": wid, "mention_index": i, "vendor_as_written": f"V{i}"}
    if model:
        row["model"] = model
    return row


def test_only_haiku_refusals_are_picked():
    papers = [paper("W1", "refusal"), paper("W2"), paper("W3", "refusal", model="gpt-6-luna"), paper("W4", "max_tokens")]
    assert refused_work_ids(papers) == ["W1"]


def test_replace_swaps_paper_and_mentions_and_tags_model():
    papers = [paper("W1", "refusal"), paper("W2", n=1)]
    mentions = [mention("W2", 0)]  # older shards have no model column in mentions
    new_papers = [paper("W1", "ok", model="gpt-6-luna", n=2)]
    new_mentions = [mention("W1", 0, "gpt-6-luna"), mention("W1", 1, "gpt-6-luna")]
    out_papers, out_mentions = replace_rows(papers, mentions, new_papers, new_mentions)
    assert out_papers[0] == new_papers[0] and out_papers[1] == papers[1]
    assert [(m["work_id"], m["model"]) for m in out_mentions] == [("W2", "claude-haiku-5-5"), ("W1", "gpt-6-luna"), ("W1", "gpt-6-luna")]
    assert all(set(m) == set(out_mentions[0]) for m in out_mentions)


def test_replace_drops_old_mentions_of_replaced_paper():
    papers = [paper("W1", "ok")]
    out_papers, out_mentions = replace_rows(papers, [mention("W1", 0)], [paper("W1", "refusal", model="gpt-6-luna")], [])
    assert out_mentions == [] and out_papers[0]["model"] == "gpt-6-luna"
