"""Experiment 4 checks; nothing is trained."""

import torch

from src.integration import whitecap_experiment as w
from src.integration.hard_negative_experiment import make_row


def test_areas_drop_unusable_and_name_sites(tmp_path):
    (tmp_path / "areas.csv").write_text(
        "area,role,event\na1,test,lake Great Slave\na2,train,Hurricane-Melissa-Oct-2025\n"
        "a3,test,Hurricane-Ian-9-26-2022\n"
    )
    (tmp_path / "labels.csv").write_text(
        f"area,label,labeled_by\na1,whitecaps,C\na2,{w.BAD},C\na3,calm,C\n"
    )
    areas = w.load_areas(tmp_path / "areas.csv", tmp_path / "labels.csv", tmp_path)
    assert [(a["area"], a["site"], a["label"]) for a in areas] == [
        ("a1", "Great Slave", "whitecaps"), ("a3", "Ian", "calm"),
    ]


def test_mining_keeps_the_hardest_then_random(monkeypatch):
    rows = [make_row("x.png", f"c{i}", 0) for i in range(20)]
    monkeypatch.setattr(w, "scores", lambda m, r, root, d: {x["candidate_id"]: int(x["candidate_id"][1:]) / 20 for x in r})
    kept = w.mine(rows, None, "cpu", ".", 3, 4, 0)
    assert [r["candidate_id"] for r in kept[:3]] == ["c19", "c18", "c17"]
    assert len(kept) == 7 and len({r["candidate_id"] for r in kept}) == 7
    assert torch is not None
