"""Tests for the way-edit pipeline in ``map_data.edits``."""

from shapely.geometry import LineString

from map_data.edits import update_segment_annotations_for_split_change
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
