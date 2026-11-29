import logging

import pytest
from shapely.geometry import LineString

from map_data.create_mapdata import process_map_data
from map_data.map_data import MapData
from map_data.utils.parsing import combine_ways
from map_data.utils.serialization import way_from_dict, way_to_dict
from map_data.utils.way import Way


def test_way_classification():
    road = Way(tags={"highway": "primary"})
    footway = Way(tags={"highway": "footway"})
    barrier = Way(tags={"barrier": "wall"})

    assert road.is_road()
    assert not road.is_footway()
    assert footway.is_footway()
    assert not footway.is_road()

    yes_tags = {"barrier": ["wall"]}
    assert barrier.is_barrier(yes_tags, {}, {})


def test_way_serialization():
    line = LineString([(0, 0), (1, 1)])
    way = Way(id=123, tags={"highway": "path"}, line=line)

    data = way_to_dict(way)
    assert data["id"] == 123
    assert data["line"].startswith("LINESTRING")

    way2 = way_from_dict(data)
    assert way2.id == way.id
    assert way2.tags == way.tags
    assert way2.line.equals(way.line)


def test_way_from_dict_missing_keys_uses_defaults():
    """A way dict without the optional keys loads with their defaults."""
    way = way_from_dict({"id": 7})

    assert way.id == 7
    assert way.is_area is False
    assert way.nodes == []
    assert way.tags == {}
    assert way.line is None
    assert not way.in_out


def test_combine_ways():
    w1 = Way(id=1, nodes=[10, 11], line=LineString([(0, 0), (1, 1)]))
    w2 = Way(id=2, nodes=[11, 12], line=LineString([(1, 1), (2, 2)]))

    ways = {1: w1, 2: w2}
    merged_ids = combine_ways([1, 2], ways)

    assert len(merged_ids) == 1
    new_way = ways[merged_ids[0]]
    assert len(new_way.nodes) == 3
    assert new_way.nodes == [10, 11, 12]
    assert new_way.line.length == pytest.approx(LineString([(0, 0), (2, 2)]).length)


def test_way_is_barrier_wildcard():
    """
    Wildcard '*' in yes_tags matches any tag value.
    """
    way = Way(tags={"barrier": "anything"})
    assert way.is_barrier({"barrier": ["*"]}, {}, {})


def test_way_is_barrier_anti_tag():
    """
    Anti-tag blocks a way that would otherwise qualify as a barrier.
    """
    way = Way(tags={"barrier": "wall", "access": "yes"})
    yes_tags = {"barrier": ["*"]}
    anti_tags = {"access": ["yes"]}
    assert not way.is_barrier(yes_tags, {}, anti_tags)


def test_combine_ways_reversed():
    """
    combine_ways handles a segment whose endpoint order is reversed.
    """
    # w1: 10→11, w2: 12→11 — they share node 11 but w2's end is first
    w1 = Way(id=1, nodes=[10, 11], line=LineString([(0, 0), (1, 0)]))
    w2 = Way(id=2, nodes=[12, 11], line=LineString([(2, 0), (1, 0)]))
    ways = {1: w1, 2: w2}
    merged_ids = combine_ways([1, 2], ways)

    assert len(merged_ids) == 1
    new_way = ways[merged_ids[0]]
    assert len(new_way.nodes) == 3
    assert new_way.nodes == [10, 11, 12]


def test_combine_ways_backward_prepend():
    """
    Starting from a middle segment, the forward pass exhausts and the
    remaining way is prepended to the FRONT of the accumulated chain
    (prev_way ends at the chain's first node).
    """
    w1 = Way(id=1, nodes=[10, 11], line=LineString([(0, 0), (1, 0)]))
    w2 = Way(id=2, nodes=[11, 12], line=LineString([(1, 0), (2, 0)]))
    w3 = Way(id=3, nodes=[12, 13], line=LineString([(2, 0), (3, 0)]))
    ways = {1: w1, 2: w2, 3: w3}

    # Merge starts at w2 (first in the ids list): forward attaches w3 at the
    # back, then w1 can only attach at the front of the chain.
    merged_ids = combine_ways([2, 3, 1], ways)

    assert len(merged_ids) == 1
    new_way = ways[merged_ids[0]]
    assert new_way.id < 0
    assert new_way.nodes == [10, 11, 12, 13]
    assert not new_way.is_area
    assert new_way.line.geom_type == "LineString"
    assert new_way.line.length == pytest.approx(3.0)


def test_combine_ways_backward_prepend_reversed_orientation():
    """
    Backward prepend where the previous way is oriented AWAY from the chain
    (its first node, not its last, matches the chain's first node), so its
    nodes must be reversed before prepending.
    """
    w1 = Way(id=1, nodes=[11, 10], line=LineString([(1, 0), (0, 0)]))
    w2 = Way(id=2, nodes=[11, 12], line=LineString([(1, 0), (2, 0)]))
    w3 = Way(id=3, nodes=[12, 13], line=LineString([(2, 0), (3, 0)]))
    ways = {1: w1, 2: w2, 3: w3}

    merged_ids = combine_ways([2, 3, 1], ways)

    assert len(merged_ids) == 1
    new_way = ways[merged_ids[0]]
    assert new_way.nodes == [10, 11, 12, 13]
    assert new_way.line.geom_type == "LineString"
    assert new_way.line.length == pytest.approx(3.0)


def test_combine_ways_closed_ring_becomes_area():
    """
    Member ways that together close a ring merge into a single area way:
    is_area is set and the geometry becomes a Polygon.
    """
    # 3-4-5 right triangle: (0,0) -> (4,0) -> (0,3) -> (0,0)
    w1 = Way(id=1, nodes=[1, 2], line=LineString([(0, 0), (4, 0)]))
    w2 = Way(id=2, nodes=[2, 3], line=LineString([(4, 0), (0, 3)]))
    w3 = Way(id=3, nodes=[3, 1], line=LineString([(0, 3), (0, 0)]))
    ways = {1: w1, 2: w2, 3: w3}

    merged_ids = combine_ways([1, 2, 3], ways)

    assert len(merged_ids) == 1
    new_way = ways[merged_ids[0]]
    assert new_way.id < 0
    assert new_way.is_area
    assert new_way.line.geom_type == "Polygon"
    assert new_way.line.area == pytest.approx(6.0)
    # The node chain closes back on the starting node
    assert new_way.nodes[0] == new_way.nodes[-1]
    assert new_way.nodes == [1, 2, 3, 1]


@pytest.mark.parametrize("with_store", [True, False])
def test_create_mapdata_warns_when_overwriting_an_annotated_map(
    tmp_path, caplog, mock_overpass_client, with_store
):
    gpx = tmp_path / "map.gpx"
    gpx.write_text('<gpx><wpt lat="50.0" lon="14.0"/><wpt lat="50.001" lon="14.001"/></gpx>')
    (tmp_path / "map.mapdata").write_text("{}")
    if with_store:
        (tmp_path / "map.annotations.json").write_text("{}")

    with caplog.at_level(logging.WARNING, logger="map_data.create_mapdata"):
        process_map_data(str(gpx), download=True)

    assert ("map.annotations.json" in caplog.text) == with_store


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", {}),
        ("# no rows\n", {}),
        ("barrier, gate\n", {"barrier": ["gate"]}),
        (" barrier ,gate\nbarrier,wall\n", {"barrier": ["gate", "wall"]}),
        ("barrier,gate\n   \n", {"barrier": ["gate"]}),
    ],
)
def test_tag_table_csv_loader(tmp_path, text, expected):
    path = tmp_path / "tags.csv"
    path.write_text(text)
    assert MapData._csv_to_dict(path) == expected


def test_tag_table_csv_loader_names_the_file_of_a_bad_row(tmp_path):
    path = tmp_path / "tags.csv"
    path.write_text("barrier,gate,wall\n")
    with pytest.raises(ValueError, match=r"tags\.csv"):
        MapData._csv_to_dict(path)
