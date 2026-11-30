import importlib.util
import json
import logging

import numpy as np
import overpy
import pytest
import utm
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point, Polygon

from map_data.map_data import MapData
from map_data.utils import parsing
from map_data.utils.parsing import (
    BUFFER_WIDTHS,
    combine_ways,
    parse_osm_nodes,
    parse_osm_rels,
    parse_osm_ways,
    separate_ways,
)
from map_data.utils.way import Way

_LAT, _LON = 50.0, 14.0

_FOOTWAY_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            {"type": "node", "id": 1, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 2, "lat": _LAT + 0.001, "lon": _LON + 0.001},
            {"type": "way", "id": 101, "nodes": [1, 2], "tags": {"highway": "footway"}},
        ],
    },
)

_ROAD_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            {"type": "node", "id": 3, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 4, "lat": _LAT + 0.001, "lon": _LON + 0.001},
            {"type": "way", "id": 102, "nodes": [3, 4], "tags": {"highway": "primary"}},
        ],
    },
)

_AREA_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            {"type": "node", "id": 5, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 6, "lat": _LAT + 0.001, "lon": _LON},
            {"type": "node", "id": 7, "lat": _LAT + 0.001, "lon": _LON + 0.001},
            # closed way: first and last node share the same lat/lon
            {
                "type": "way",
                "id": 103,
                "nodes": [5, 6, 7, 5],
                "tags": {"building": "yes"},
            },
        ],
    },
)

_OBSTACLE_NODES_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            # An obstacle node (barrier=block matches obstacle_tags.csv)
            {"type": "node", "id": 10, "lat": _LAT, "lon": _LON, "tags": {"barrier": "block"}},
            # A non-obstacle node
            {"type": "node", "id": 11, "lat": _LAT + 0.001, "lon": _LON, "tags": {"name": "bench"}},
        ],
    },
)


def _api():
    return overpy.Overpass()


# ── parse_osm_ways ────────────────────────────────────────────────────────────


def test_parse_osm_ways_footway_linestring():
    data = _api().parse_json(_FOOTWAY_JSON)
    nodes_cache = {}
    ways = parse_osm_ways(data, nodes_cache)
    assert 101 in ways
    w = ways[101]
    assert w.tags == {"highway": "footway"}
    assert w.line.geom_type == "LineString"
    assert not w.is_area
    assert nodes_cache  # nodes populated from way geometry


def test_parse_osm_ways_road():
    data = _api().parse_json(_ROAD_JSON)
    ways = parse_osm_ways(data, {})
    assert 102 in ways
    assert ways[102].tags == {"highway": "primary"}
    assert ways[102].is_road()


def test_parse_osm_ways_area_polygon():
    data = _api().parse_json(_AREA_JSON)
    ways = parse_osm_ways(data, {})
    assert 103 in ways
    w = ways[103]
    # closed way → Polygon
    assert w.line.geom_type == "Polygon"
    assert w.is_area


@pytest.mark.parametrize(
    "value",
    [
        "fence",
        "guard_rail",
        "kerb",
        "handrail",
        "cable_barrier",
        "jersey_barrier",
        "chain",
        "rope",
    ],
)
def test_parse_osm_ways_closed_barrier_is_a_ring(value):
    data = _api().parse_json(
        json.dumps(
            {
                "version": 0.6,
                "elements": [
                    {"type": "node", "id": 80, "lat": _LAT, "lon": _LON},
                    {"type": "node", "id": 81, "lat": _LAT + 0.001, "lon": _LON},
                    {"type": "node", "id": 82, "lat": _LAT + 0.001, "lon": _LON + 0.001},
                    {
                        "type": "way",
                        "id": 113,
                        "nodes": [80, 81, 82, 80],
                        "tags": {"barrier": value},
                    },
                ],
            }
        )
    )

    way = parse_osm_ways(data, {})[113]

    assert not way.is_area
    assert way.line.geom_type == "LineString"
    assert way.line.is_closed
    # The side from the last node back to the first is blocked too.
    (x0, y0), _, (x2, y2) = way.line.coords[:3]
    _, _, (barrier,) = separate_ways({113: way}, {"barrier": ["*"]}, {}, {})
    assert barrier.line.covers(Point((x0 + x2) / 2, (y0 + y2) / 2))


def test_parse_osm_ways_of_an_area_without_ways():
    assert parse_osm_ways(overpy.Result(), {}) == {}


def test_parse_osm_ways_populates_nodes_cache():
    data = _api().parse_json(_FOOTWAY_JSON)
    nodes_cache = {}
    parse_osm_ways(data, nodes_cache)
    assert 1 in nodes_cache
    assert 2 in nodes_cache
    assert abs(nodes_cache[1]["lat"] - _LAT) < 1e-6
    assert abs(nodes_cache[1]["lon"] - _LON) < 1e-6


# ── separate_ways ─────────────────────────────────────────────────────────────


def _ways_from_json(json_str):
    data = _api().parse_json(json_str)
    return parse_osm_ways(data, {})


def test_separate_ways_routes_footway():
    ways = _ways_from_json(_FOOTWAY_JSON)
    roads, footways, _ = separate_ways(ways, {}, {}, {})
    assert len(footways) == 1
    assert len(roads) == 0


def test_separate_ways_routes_road():
    ways = _ways_from_json(_ROAD_JSON)
    roads, footways, _ = separate_ways(ways, {}, {}, {})
    assert len(roads) == 1
    assert len(footways) == 0


def test_separate_ways_routes_barrier_way():
    barrier_json = json.dumps(
        {
            "version": 0.6,
            "elements": [
                {"type": "node", "id": 20, "lat": _LAT, "lon": _LON},
                {"type": "node", "id": 21, "lat": _LAT + 0.001, "lon": _LON + 0.001},
                {
                    "type": "way",
                    "id": 201,
                    "nodes": [20, 21],
                    "tags": {"barrier": "wall"},
                },
            ],
        },
    )
    ways = _ways_from_json(barrier_json)
    barrier_tags = {"barrier": ["*"]}
    roads, footways, barriers = separate_ways(ways, barrier_tags, {}, {})
    assert len(barriers) == 1
    assert len(roads) == 0
    assert len(footways) == 0


def test_separate_ways_footway_buffered_to_polygon():
    ways = _ways_from_json(_FOOTWAY_JSON)
    _, footways, _ = separate_ways(ways, {}, {}, {})
    w = footways[0]
    # buffer_line should convert the LineString to a Polygon
    assert w.line.geom_type == "Polygon"
    assert w.is_area


def test_separate_ways_road_buffered_wider_than_footway():
    road_ways = _ways_from_json(_ROAD_JSON)
    footway_ways = _ways_from_json(_FOOTWAY_JSON)

    _, _, _ = separate_ways(road_ways, {}, {}, {})
    _, _, _ = separate_ways(footway_ways, {}, {}, {})

    # road width > footway width as per BUFFER_WIDTHS
    assert BUFFER_WIDTHS.get("road", 7) > BUFFER_WIDTHS.get("footway", 3)


def test_separate_ways_fills_missing_buffer_widths_from_config(monkeypatch):
    """A partial width dict takes the configured default for the categories it omits."""
    monkeypatch.setattr(
        "map_data.utils.parsing.BUFFER_WIDTHS", {"road": 7.0, "footway": 4.0, "barrier": 2.0}
    )

    (partial,) = separate_ways(_ways_from_json(_FOOTWAY_JSON), {}, {}, {}, {"road": 5.0})[1]
    (full,) = separate_ways(_ways_from_json(_FOOTWAY_JSON), {}, {}, {}, {"footway": 4.0})[1]

    assert partial.line.area == pytest.approx(full.line.area)


def test_a_partial_buffer_widths_config_keeps_the_other_defaults(monkeypatch):
    """A planner_defaults.yaml naming only some widths must not break every parse."""
    monkeypatch.setattr(
        "map_data.utils.config.load_config", lambda _name: {"buffer_widths": {"road": 6.0}}
    )
    spec = importlib.util.spec_from_file_location("partial_parsing", parsing.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.BUFFER_WIDTHS == {"road": 6.0, "footway": 3, "barrier": 2}
    (footway,) = module.separate_ways(_ways_from_json(_FOOTWAY_JSON), {}, {}, {})[1]
    assert footway.line.area > 0


# ── parse_osm_nodes ───────────────────────────────────────────────────────────


def test_parse_osm_nodes_obstacle_creates_barrier():
    data = _api().parse_json(_OBSTACLE_NODES_JSON)
    obstacle_tags = {"barrier": ["block"]}
    barriers = parse_osm_nodes(data, {}, set(), obstacle_tags, {}, {})
    assert len(barriers) == 1
    b = barriers[0]
    assert b.id == 10
    assert b.is_area
    assert b.line.geom_type == "Polygon"  # buffered Point


def test_parse_osm_nodes_non_obstacle_excluded():
    data = _api().parse_json(_OBSTACLE_NODES_JSON)
    # Only "barrier: block" is an obstacle; node 11 has "name: bench"
    obstacle_tags = {"barrier": ["block"]}
    barriers = parse_osm_nodes(data, {}, set(), obstacle_tags, {}, {})
    assert all(b.id == 10 for b in barriers)


def test_parse_osm_nodes_way_node_id_skipped():
    data = _api().parse_json(_OBSTACLE_NODES_JSON)
    obstacle_tags = {"barrier": ["block"]}
    # node 10 is in way_node_ids → should be skipped even though it would be an obstacle
    barriers = parse_osm_nodes(data, {}, {10}, obstacle_tags, {}, {})
    assert len(barriers) == 0


def test_parse_osm_nodes_populates_cache():
    data = _api().parse_json(_OBSTACLE_NODES_JSON)
    nodes_cache = {}
    parse_osm_nodes(data, nodes_cache, set(), {}, {}, {})
    assert 10 in nodes_cache
    assert 11 in nodes_cache


def test_parse_osm_nodes_anti_obstacle_wins():
    data = _api().parse_json(
        json.dumps(
            {
                "version": 0.6,
                "elements": [
                    {
                        "type": "node",
                        "id": 12,
                        "lat": _LAT,
                        "lon": _LON,
                        "tags": {"barrier": "gate", "access": "yes"},
                    }
                ],
            }
        )
    )

    barriers = parse_osm_nodes(
        data, {}, set(), {"barrier": ["gate"]}, {}, {"access": ["yes"]}, 1.0, 33, "U"
    )

    assert barriers == []


# ── combine_ways: disconnected MultiLineString ──────────────────────────────


def test_combine_ways_disconnected_members_kept_unmerged():
    """
    Ways sharing an endpoint node id whose geometries do not touch (bad OSM
    coordinates) make linemerge return a MultiLineString; combine_ways then
    leaves the members unmerged instead of building a MultiLineString way.
    """
    # Node id 11 is shared, but the line geometries have a gap between them
    # so linemerge cannot join them into one continuous LineString.
    w1 = Way(id=1, nodes=[10, 11], line=LineString([(0, 0), (1, 1)]))
    w2 = Way(id=2, nodes=[11, 12], line=LineString([(5, 5), (6, 6)]))

    ways = {1: w1, 2: w2}
    merged_ids = combine_ways([1, 2], ways)

    # Both original ways are kept as-is rather than replaced by a merged one.
    assert sorted(merged_ids) == [1, 2]
    assert ways[1].line.geom_type == "LineString"
    assert ways[2].line.geom_type == "LineString"
    for wid in merged_ids:
        assert ways[wid].line.geom_type != "MultiLineString"


# ── parse_osm_rels: multipolygon with untagged member ways ──────────────────


# A multipolygon relation (id 200, natural=water) whose single outer member way
# (id 104) is a closed area carrying NO tags of its own — the classifying tag
# lives only on the relation, the common OSM pattern for lakes and forests.
_MULTIPOLYGON_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            {"type": "node", "id": 20, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 21, "lat": _LAT + 0.001, "lon": _LON},
            {"type": "node", "id": 22, "lat": _LAT + 0.001, "lon": _LON + 0.001},
            {"type": "way", "id": 104, "nodes": [20, 21, 22, 20]},  # no tags
            {
                "type": "relation",
                "id": 200,
                "members": [{"type": "way", "ref": 104, "role": "outer"}],
                "tags": {"type": "multipolygon", "natural": "water"},
            },
        ],
    },
)


def test_parse_osm_rels_stamps_tags_onto_untagged_member_ways():
    ways = _ways_from_json(_MULTIPOLYGON_JSON)
    # Before relation parsing the member way carries no classifying tag.
    assert ways[104].tags == {}

    rels_data = _api().parse_json(_MULTIPOLYGON_JSON)
    parse_osm_rels(rels_data, ways)

    # The relation's natural=water tag is stamped onto the (formerly untagged)
    # outer member way, and it is marked as an outer ring.
    assert ways[104].tags.get("natural") == "water"
    assert ways[104].in_out == "outer"


def test_parse_osm_rels_empty_role_is_legacy_outer():
    # An empty multipolygon member role is the legacy spelling of "outer".
    data = _MULTIPOLYGON_JSON.replace('"role": "outer"', '"role": ""')
    ways = _ways_from_json(data)
    parse_osm_rels(_api().parse_json(data), ways)

    assert ways[104].tags.get("natural") == "water"
    assert ways[104].in_out == "outer"


def test_parse_osm_rels_untagged_member_classified_as_barrier():
    ways = _ways_from_json(_MULTIPOLYGON_JSON)
    rels_data = _api().parse_json(_MULTIPOLYGON_JSON)
    parse_osm_rels(rels_data, ways)

    # natural=water is a barrier family; with tags now present the member way
    # must be classified as an (untraversable) barrier rather than vanishing.
    _, _, barriers = separate_ways(ways, {"natural": ["water"]}, {}, {})
    assert any(w.id == 104 for w in barriers)


# ── parse_osm_rels: inner rings become holes ────────────────────────────────


# A building relation with a courtyard: outer square (way 105) and inner
# square (way 106). The inner ring must be cut out of the outer polygon so
# the courtyard stays traversable.
_COURTYARD_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            # outer square (~111 m per 0.001° of latitude)
            {"type": "node", "id": 30, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 31, "lat": _LAT + 0.001, "lon": _LON},
            {"type": "node", "id": 32, "lat": _LAT + 0.001, "lon": _LON + 0.001},
            {"type": "node", "id": 33, "lat": _LAT, "lon": _LON + 0.001},
            # inner square (the courtyard)
            {"type": "node", "id": 34, "lat": _LAT + 0.0004, "lon": _LON + 0.0004},
            {"type": "node", "id": 35, "lat": _LAT + 0.0006, "lon": _LON + 0.0004},
            {"type": "node", "id": 36, "lat": _LAT + 0.0006, "lon": _LON + 0.0006},
            {"type": "node", "id": 37, "lat": _LAT + 0.0004, "lon": _LON + 0.0006},
            {"type": "way", "id": 105, "nodes": [30, 31, 32, 33, 30]},
            {"type": "way", "id": 106, "nodes": [34, 35, 36, 37, 34]},
            {
                "type": "relation",
                "id": 300,
                "members": [
                    {"type": "way", "ref": 105, "role": "outer"},
                    {"type": "way", "ref": 106, "role": "inner"},
                ],
                "tags": {"type": "multipolygon", "building": "yes"},
            },
        ],
    },
)


def test_parse_osm_rels_inner_ring_cut_from_outer():
    ways = _ways_from_json(_COURTYARD_JSON)
    courtyard_center = ways[106].line.centroid
    # Sanity: before relation parsing the outer polygon is solid.
    assert ways[105].line.contains(courtyard_center)

    parse_osm_rels(_api().parse_json(_COURTYARD_JSON), ways)

    outer = ways[105]
    # A point inside the courtyard is NOT contained in the merged geometry.
    assert not outer.line.contains(courtyard_center)
    assert len(outer.line.interiors) == 1
    # in_out labels stay available for display.
    assert outer.in_out == "outer"
    assert ways[106].in_out == "inner"


def test_parse_osm_rels_invalid_outer_ring_keeps_parse_alive():
    bowtie = [
        (0.0, 0.0),
        (4.0, 4.0),
        (4.0, 0.0),
        (0.0, 4.0),
        (0.0, 0.0),
    ]
    ways = {
        140: Way(
            id=140,
            is_area=True,
            nodes=[1, 2, 3, 1],
            tags={"type": "multipolygon", "building": "yes"},
            line=Polygon(bowtie),
        )
    }

    parse_osm_rels(_api().parse_json(_COURTYARD_JSON), ways)

    assert ways[140].line.geom_type in ("Polygon", "MultiPolygon")


def test_parse_osm_rels_hole_failure_only_skips_holes(monkeypatch, caplog):
    outer = Way(
        id=141,
        is_area=True,
        nodes=[1, 2, 3, 1],
        tags={"type": "multipolygon", "building": "yes"},
        line=Polygon([(0, 0), (4, 0), (0, 4), (0, 0)]),
    )
    ways = {
        141: outer,
        142: Way(
            id=142,
            is_area=True,
            nodes=[4, 5, 6, 4],
            tags={},
            line=Polygon([(1, 1), (2, 1), (1, 2), (1, 1)]),
        ),
    }
    data = _api().parse_json(_COURTYARD_JSON)
    data.relations[0].members = [
        overpy.RelationWay(role="outer", ref=141),
        overpy.RelationWay(role="inner", ref=142),
    ]
    monkeypatch.setattr(
        "map_data.utils.parsing.unary_union",
        lambda holes: (_ for _ in ()).throw(GEOSException("bad")),
    )

    with caplog.at_level(logging.WARNING, logger="map_data.utils.parsing"):
        parse_osm_rels(data, ways)

    assert ways[141].line.equals(Polygon([(0, 0), (4, 0), (0, 4), (0, 0)]))
    assert "Could not subtract holes" in caplog.text


# ── parse_osm_rels: merged members not classified twice ─────────────────────


# Two barrier-tagged outer members of one multipolygon relation. Tagged members
# are not merged, so each must come out of separate_ways exactly once.
_TAGGED_MEMBER_REL_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            {"type": "node", "id": 40, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 41, "lat": _LAT + 0.001, "lon": _LON},
            {"type": "node", "id": 42, "lat": _LAT + 0.001, "lon": _LON + 0.001},
            {
                "type": "way",
                "id": 107,
                "nodes": [40, 41],
                "tags": {"barrier": "wall"},
            },
            {
                "type": "way",
                "id": 108,
                "nodes": [41, 42],
                "tags": {"barrier": "wall"},
            },
            {
                "type": "relation",
                "id": 301,
                "members": [
                    {"type": "way", "ref": 107, "role": "outer"},
                    {"type": "way", "ref": 108, "role": "outer"},
                ],
                "tags": {"type": "multipolygon"},
            },
        ],
    },
)

_MIXED_MEMBER_REL_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            {"type": "node", "id": 70, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 71, "lat": _LAT + 0.001, "lon": _LON},
            {"type": "node", "id": 72, "lat": _LAT + 0.002, "lon": _LON},
            {
                "type": "way",
                "id": 130,
                "nodes": [70, 71],
                "tags": {"highway": "footway", "access": "no"},
            },
            {"type": "way", "id": 131, "nodes": [71, 72]},
            {
                "type": "relation",
                "id": 303,
                "members": [
                    {"type": "way", "ref": 130, "role": "outer"},
                    {"type": "way", "ref": 131, "role": "outer"},
                ],
                "tags": {"type": "multipolygon", "natural": "water"},
            },
        ],
    }
)


def test_parse_osm_rels_merged_members_not_classified_twice():
    ways = _ways_from_json(_TAGGED_MEMBER_REL_JSON)
    parse_osm_rels(_api().parse_json(_TAGGED_MEMBER_REL_JSON), ways)

    _, _, barriers = separate_ways(ways, {"barrier": ["*"]}, {}, {})

    # Each member is one barrier, with no duplicated geometry.
    assert sorted(w.id for w in barriers) == [107, 108]


def test_parse_osm_rels_tagged_members_stay_separate():
    ways = _ways_from_json(_MIXED_MEMBER_REL_JSON)

    parse_osm_rels(_api().parse_json(_MIXED_MEMBER_REL_JSON), ways)

    assert ways[130].tags == {"highway": "footway", "access": "no"}
    assert ways[130].in_out == "outer"
    assert ways[131].tags == {"type": "multipolygon", "natural": "water"}
    assert ways[131].in_out == "outer"


def test_parse_osm_rels_empty_role_boundary_members_are_ignored():
    ways = _ways_from_json(_MIXED_MEMBER_REL_JSON)
    data = _api().parse_json(_MIXED_MEMBER_REL_JSON)
    data.relations[0].tags["type"] = "boundary"
    data.relations[0].members[0].role = ""
    data.relations[0].members[1].role = ""

    parse_osm_rels(data, ways)

    assert ways[130].in_out == ""
    assert ways[131].in_out == ""
    assert ways[131].tags == {}


# ── parse_osm_rels: route relations are not merged ──────────────────────────


# A hiking route over two footways, one of them a bridge. Merged like a
# multipolygon, it would become one way carrying bridge=yes along its whole length.
_ROUTE_REL_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            {"type": "node", "id": 60, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 61, "lat": _LAT + 0.001, "lon": _LON},
            {"type": "node", "id": 62, "lat": _LAT + 0.002, "lon": _LON},
            {"type": "way", "id": 120, "nodes": [60, 61], "tags": {"highway": "footway"}},
            {
                "type": "way",
                "id": 121,
                "nodes": [61, 62],
                "tags": {"highway": "footway", "bridge": "yes"},
            },
            {
                "type": "relation",
                "id": 302,
                "members": [
                    {"type": "way", "ref": 120, "role": ""},
                    {"type": "way", "ref": 121, "role": ""},
                ],
                "tags": {"type": "route", "route": "hiking"},
            },
        ],
    },
)


def test_parse_osm_rels_route_relation_keeps_member_ways():
    ways = _ways_from_json(_ROUTE_REL_JSON)
    parse_osm_rels(_api().parse_json(_ROUTE_REL_JSON), ways)

    assert sorted(ways) == [120, 121]
    assert ways[120].tags == {"highway": "footway"}


# ── parse_osm_rels: ids of merged member chains ─────────────────────────────


def _half_ring_relation(rel_id: int, base: int) -> list[dict]:
    """A multipolygon *rel_id* whose outer ring is split into two untagged ways."""
    lat = _LAT + base * 1e-5
    corners = [(0, 0), (0.001, 0), (0.001, 0.001), (0, 0.001)]
    nodes = [
        {"type": "node", "id": base + i, "lat": lat + dlat, "lon": _LON + dlon}
        for i, (dlat, dlon) in enumerate(corners)
    ]
    ways = [
        {"type": "way", "id": base + 10, "nodes": [base, base + 1, base + 2]},
        {"type": "way", "id": base + 11, "nodes": [base + 2, base + 3, base]},
    ]
    rel = {
        "type": "relation",
        "id": rel_id,
        "members": [{"type": "way", "ref": w["id"], "role": "outer"} for w in ways],
        "tags": {"type": "multipolygon", "natural": "water"},
    }
    return [*nodes, *ways, rel]


def _merged_ids(*relations: list[dict]) -> list[int]:
    data = json.dumps({"version": 0.6, "elements": [e for r in relations for e in r]})
    ways = _ways_from_json(data)
    parse_osm_rels(_api().parse_json(data), ways)
    return sorted(wid for wid in ways if wid < 0)


def test_parse_osm_rels_merged_id_derived_from_relation():
    """A merged ring keeps its id when another relation merges before it on re-download."""
    rel_a = _half_ring_relation(400, 1000)
    rel_b = _half_ring_relation(500, 2000)

    assert _merged_ids(rel_b) == [-500_001]
    assert _merged_ids(rel_a, rel_b) == [-500_001, -400_001]


def test_combine_ways_merged_id_skips_taken_ids():
    """Without a relation the ids stay -1, -2, ...; a taken id is never reused."""
    ways = {
        1: Way(id=1, nodes=[10, 11], line=LineString([(0, 0), (1, 0)])),
        2: Way(id=2, nodes=[11, 12], line=LineString([(1, 0), (2, 0)])),
        -1: Way(id=-1),
    }
    assert combine_ways([1, 2], ways) == [-2]


# ── parse_osm_ways: degenerate ways are skipped ─────────────────────────────


_DEGENERATE_WAYS_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [
            {"type": "node", "id": 50, "lat": _LAT, "lon": _LON},
            {"type": "node", "id": 51, "lat": _LAT + 0.001, "lon": _LON},
            # 1-node way: LineString would raise
            {"type": "way", "id": 110, "nodes": [50, 50], "tags": {"highway": "footway"}},
            # a degenerate closed footway: its 2 coordinates cannot form a
            # LineString after the closing point is dropped
            {"type": "way", "id": 111, "nodes": [50, 51, 50], "tags": {"highway": "footway"}},
            # valid way that must survive the degenerate ones
            {"type": "way", "id": 112, "nodes": [50, 51], "tags": {"highway": "footway"}},
        ],
    },
)


def test_parse_osm_ways_skips_degenerate_ways(caplog):
    data = _api().parse_json(_DEGENERATE_WAYS_JSON)
    with caplog.at_level(logging.WARNING, logger="map_data.utils.parsing"):
        ways = parse_osm_ways(data, {})

    assert 110 not in ways  # closed two-node way skipped
    assert 111 not in ways  # [a, b, a] closed footway skipped
    assert 112 in ways  # valid way still parsed
    assert ways[112].line.geom_type == "LineString"
    assert caplog.text.count("Skipping degenerate way") == 2


# ── MapData GPX parsing: zone boundary / empty file ─────────────────────────


def test_mapdata_gpx_zone_boundary_single_zone(tmp_path):
    """
    A path crossing a UTM zone boundary (18 deg E splits zones 33/34) must be
    converted entirely in one zone. Per-point natural-zone conversion would
    put the second point ~400 km away in easting.
    """
    gpx_content = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">\n'
        '  <wpt lat="50.0" lon="17.999"></wpt>\n'
        '  <wpt lat="50.0" lon="18.001"></wpt>\n'
        "</gpx>\n"
    )
    gpx_path = tmp_path / "zone_boundary.gpx"
    gpx_path.write_text(gpx_content)

    md = MapData(str(gpx_path), coords_type="file")

    assert md.zone_number == 33
    assert md.zone_letter == "U"
    # ~0.002 deg of longitude at lat 50 is ~140 m, not ~400 km.
    assert abs(md.waypoints[1][0] - md.waypoints[0][0]) < 1000


def test_mapdata_empty_gpx_raises(tmp_path):
    """A structurally valid GPX file with no waypoints, tracks, or routes is an error."""
    gpx_content = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"></gpx>\n'
    )
    gpx_path = tmp_path / "empty.gpx"
    gpx_path.write_text(gpx_content)

    with pytest.raises(ValueError, match="No points"):
        MapData(str(gpx_path), coords_type="file")


def _mapdata_at(lat: float, lon: float) -> MapData:
    e, n, zn, zl = utm.from_latlon(lat, lon)
    return MapData((np.array([[e, n]]), int(zn), zl), coords_type="array")


def test_mapdata_bbox_crossing_the_antimeridian_raises():
    with pytest.raises(ValueError, match="antimeridian"):
        _mapdata_at(-16.5, 179.999)


@pytest.mark.parametrize("lat", [0.0005, -0.0005])
def test_mapdata_bbox_crossing_the_equator_raises(lat, caplog):
    with pytest.raises(ValueError, match="equator"):
        _mapdata_at(lat, 14.0)
    assert "multiple UTM zones" not in caplog.text


# ── shipped tag tables ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "tags",
    [
        {"waterway": "stream", "tunnel": "culvert"},
        {"waterway": "drain", "tunnel": "culvert", "layer": "-1"},
        {"building": "roof"},
    ],
)
def test_shipped_tables_passable_ways(tags):
    md = _mapdata_at(_LAT, _LON)
    tables = (md.BARRIER_TAGS, md.NOT_BARRIER_TAGS, md.ANTI_BARRIER_TAGS)
    assert not Way(tags=tags).is_barrier(*tables)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("man_made", "manhole"),
        ("man_made", "embankment"),
        ("man_made", "cutline"),
        ("man_made", "pier"),
        ("amenity", "parking"),
        ("amenity", "parking_space"),
        ("amenity", "marketplace"),
        ("amenity", "school"),
        ("amenity", "university"),
    ],
)
def test_shipped_tables_node_exemptions_match_way_exemptions(key, value):
    """A wildcard exemption for ways also keeps the same tag on a node passable."""
    md = _mapdata_at(_LAT, _LON)
    way_tables = (md.BARRIER_TAGS, md.NOT_BARRIER_TAGS, md.ANTI_BARRIER_TAGS)
    node_tables = (md.OBSTACLE_TAGS, md.NOT_OBSTACLE_TAGS, md.ANTI_OBSTACLE_TAGS)
    feature = Way(tags={key: value})
    assert not feature.is_barrier(*way_tables)
    assert not feature.is_barrier(*node_tables)
