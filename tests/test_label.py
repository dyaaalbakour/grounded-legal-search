from gls.config import load_config
from gls.items import load_items
from gls.label import human_pass, load_labels, save_label


def test_items_are_blind_complete_and_stable():
    cfg = load_config()
    items = load_items(cfg)
    assert len(items) == 60
    assert len({(i.qid, i.variant) for i in items}) == 60
    assert all(i.item.startswith("i") and i.variant not in i.item for i in items)
    assert [i.item for i in items] == [f"i{n:02d}" for n in range(1, 61)]
    assert [(i.qid, i.variant) for i in items] == [(i.qid, i.variant) for i in load_items(cfg)]
    assert {i.variant for i in items[:10]} == {"V4", "V7"}  # mixed, not grouped by variant


def test_last_label_wins_and_only_supported_or_right_declines_pass(tmp_path):
    cfg = load_config()
    item = load_items(cfg)[0]
    path = tmp_path / "labels.jsonl"
    save_label(path, item, "partly", "")
    save_label(path, item, "supported", "fixed")
    labels = load_labels(path)
    assert labels[item.item]["label"] == "supported" and labels[item.item]["note"] == "fixed"
    assert human_pass("supported") and human_pass("decline_correct")
    assert not any(map(human_pass, ["partly", "unsupported", "decline_wrong"]))
