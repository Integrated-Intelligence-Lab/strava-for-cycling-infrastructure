"""Tests the register of flagged places and corrections."""

import json

import pandas as pd
import pytest

from scripts import export_site_data
from scripts.matching import match_strava_infrastructure as matching_script


@pytest.fixture(name="corrections")
def _corrections() -> dict:
    """Loads the register."""
    return json.loads(matching_script.CORRECTIONS_FILE.read_text("utf-8"))


def _all_segments(corrections: dict) -> list[int]:
    """Lists every corrected segment."""
    fixes = corrections["matching_fixes"].values()
    places = corrections["flagged_places"]
    return sum([p.get("segments", []) for p in places] + list(fixes), [])


def test_every_flagged_place_is_documented(corrections: dict) -> None:
    """Each place says what is listed, what was seen, and how we know."""
    for place in corrections["flagged_places"]:
        assert place["status"] in export_site_data.FLAG_STATUSES
        assert place["treated_as"] in ("separated", "not_separated")
        assert place["listed"] and place["seen"] and place["flagged"]
        assert all(e["source"] and e["date"] for e in place["evidence"])
        assert ("street" in place) != ("segments" in place)
        if place["status"] == "confirmed":
            sources = {e["source"] for e in place["evidence"]}
            assert "Street photos" in sources


def test_no_segment_is_corrected_twice(corrections: dict) -> None:
    """A segment cannot get two different labels."""
    segments = _all_segments(corrections)
    assert len(segments) == len(set(segments))


def test_corrections_are_applied(corrections: dict) -> None:
    """Listed segments get their label, and all others keep theirs."""
    segments = _all_segments(corrections)
    labels = pd.DataFrame({"edge_uid": [*segments, 1, 2]})
    labels["has_separated_path"] = [None] * len(segments) + [True, False]
    result = matching_script.apply_manual_labels(labels)
    result = result.set_index("edge_uid")["has_separated_path"]
    fixes = corrections["matching_fixes"]
    assert result[fixes["separated"]].eq(True).all()
    assert result[fixes["not_separated"]].eq(False).all()
    for place in corrections["flagged_places"]:
        expected = place["treated_as"] == "separated"
        assert result[place.get("segments", [])].eq(expected).all()
    assert result[1] and not result[2]


def test_unknown_segment_stops_the_matching() -> None:
    """A typing error in the register is noticed."""
    labels = pd.DataFrame({"edge_uid": [1], "has_separated_path": [True]})
    with pytest.raises(ValueError, match="Unknown segments"):
        matching_script.apply_manual_labels(labels)
