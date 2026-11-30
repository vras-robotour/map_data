"""Tests for the way-edit pipeline in ``map_data.edits``."""

import pytest
import utm
from shapely.geometry import LineString, Polygon

from map_data import edits
from map_data.edits import (
    apply_node_position_overrides,
    rebuild_way_without_nodes,
    update_segment_annotations_for_split_change,
)
from map_data.utils.way import Way


def _way():
    """Way 7 with nodes 1..5 along the x axis."""
    return Way(
        id=7,
        nodes=[1, 2, 3, 4, 5],
        tags={"highway": "footway"},
        line=LineString([(x, 0) for x in range(5)]),
        in_out="",
    )


def _node_edit(way_id, node_id):
    return {"type": "node", "way_id": way_id, "node_id": node_id, "ts": 0}


def test_a_new_split_renumbers_the_segment_edits():
    # Split at 3 into [1, 2, 3] and [-1, 4, 5] (-1 is 3's detached copy), then also at 4.
    store = {
        "split_ways": {"7": [3, 4]},
        "detached_nodes": [
            {"way_id": 7, "node_id": 3, "id": -1},
            {"way_id": 7, "node_id": 4, "id": -2},
        ],
        "deleted_ways": [{"id": "7:1"}, {"id": 99}],
        "deleted_nodes": [
            {"way_id": "7:0", "node_id": 2},
            {"way_id": "7:1", "node_id": -1},
            {"way_id": "7:1", "node_id": 5},
        ],
        "change_log": [
            {"type": "way", "id": "7:1", "ts": 0},
            _node_edit("7:0", 2),
            _node_edit("7:1", -1),
            _node_edit("7:1", 5),
            {"type": "split", "way_id": 7, "node_id": 3, "ts": 0},
        ],
    }

    update_segment_annotations_for_split_change(store, 7, _way(), [3], [3, 4])

    # New segments [1, 2, 3], [-1, 4], [-2, 5]: the old second one is split in two.
    assert store["deleted_ways"] == [{"id": 99}, {"id": "7:1"}, {"id": "7:2"}]
    assert store["deleted_nodes"] == [
        {"way_id": "7:0", "node_id": 2},
        {"way_id": "7:1", "node_id": -1},
        {"way_id": "7:2", "node_id": 5},
    ]
    assert [(e["type"], e.get("id", e.get("way_id"))) for e in store["change_log"]] == [
        ("way", "7:1"),
        ("way", "7:2"),
        ("node", "7:0"),
        ("node", "7:1"),
        ("node", "7:2"),
        ("split", 7),
    ]


def test_unsplitting_moves_the_segment_edits_to_the_plain_id():
    store = {
        "deleted_ways": [{"id": "7:0"}, {"id": "7:1"}],
        "deleted_nodes": [{"way_id": "7:0", "node_id": 2}, {"way_id": "7:1", "node_id": 5}],
        "change_log": [_node_edit("7:0", 2), _node_edit("7:1", 5)],
    }

    update_segment_annotations_for_split_change(store, 7, _way(), [3], [])

    assert store["deleted_ways"] == [{"id": 7}]
    assert store["deleted_nodes"] == [{"way_id": 7, "node_id": 2}, {"way_id": 7, "node_id": 5}]
    assert [e["way_id"] for e in store["change_log"]] == [7, 7]


def test_unsplitting_one_deleted_segment_keeps_the_way():
    store = {"deleted_ways": [{"id": "7:1"}], "change_log": [{"type": "way", "id": "7:1"}]}

    update_segment_annotations_for_split_change(store, 7, _way(), [3], [])

    assert store["deleted_ways"] == []
    assert store["change_log"] == []


# ── polygon rebuild fallbacks ────────────────────────────────────────────────

_E0, _N0, _ZN, _ZL = utm.from_latlon(50.0, 14.0)


def _cache(points):
    """``nodes_cache`` for ``{node id: (dx, dy)}`` metres from the origin."""
    return {
        nid: dict(zip(("lat", "lon"), utm.to_latlon(_E0 + x, _N0 + y, _ZN, _ZL), strict=True))
        for nid, (x, y) in points.items()
    }


_SQUARE = {1: (0, 0), 2: (10, 0), 3: (10, 10), 4: (0, 10)}
_BENT = {1: (0, 0), 2: (10, 0), 3: (10, 10)}


def _closed_way(tags):
    ring = [(_E0 + x, _N0 + y) for x, y in _SQUARE.values()]
    return Way(id=8, nodes=[1, 2, 3, 4, 1], tags=tags, line=Polygon(ring), in_out="")


def _buffered_way(points):
    line = LineString([(_E0 + x, _N0 + y) for x, y in points.values()])
    return Way(id=9, nodes=list(points), tags={"highway": "footway"}, line=line.buffer(1.5))


def _broken(*args, **kwargs):
    raise ValueError("broken")


@pytest.mark.parametrize(
    ("tags", "category"),
    [({"building": "yes"}, "barrier"), ({"highway": "pedestrian", "area": "yes"}, "footway")],
)
def test_a_flat_area_cut_below_a_triangle_is_dropped(tags, category):
    way, cache = _closed_way(tags), _cache(_SQUARE)
    triangle = rebuild_way_without_nodes(way, {3}, _ZN, _ZL, cache, category=category)
    assert triangle.line.area == pytest.approx(50.0, rel=1e-3)
    assert rebuild_way_without_nodes(way, {3, 4}, _ZN, _ZL, cache, category=category) is None


def test_a_failed_rebuffer_falls_back_to_a_flat_ring(monkeypatch):
    monkeypatch.setattr(edits, "_rebuild_polygon", _broken)
    move = {3: _cache({3: (10, 20)})[3]}

    moved = apply_node_position_overrides(_buffered_way(_BENT), move, _ZN, _ZL, _cache(_BENT))
    assert moved.line.geom_type == "Polygon"
    assert moved.line.exterior.coords[2] == pytest.approx((_E0 + 10, _N0 + 20), abs=1e-3)

    rebuilt = rebuild_way_without_nodes(_buffered_way(_BENT), {2}, _ZN, _ZL, _cache(_BENT))
    assert rebuilt.line.geom_type == "LineString", "a failed rebuffer keeps the centerline"


def test_a_failed_rebuffer_of_a_two_node_way_drops_it(monkeypatch):
    monkeypatch.setattr(edits, "_rebuild_polygon", _broken)
    two = {1: (0, 0), 2: (10, 0)}
    move = {2: _cache({2: (20, 0)})[2]}
    assert apply_node_position_overrides(_buffered_way(two), move, _ZN, _ZL, _cache(two)) is None


def test_an_invalid_flat_ring_drops_the_way(monkeypatch):
    monkeypatch.setattr(edits, "_rebuild_polygon", _broken)
    monkeypatch.setattr(edits, "_SPoly", _broken)
    move = {3: _cache({3: (10, 20)})[3]}
    assert (
        apply_node_position_overrides(_buffered_way(_BENT), move, _ZN, _ZL, _cache(_BENT)) is None
    )
