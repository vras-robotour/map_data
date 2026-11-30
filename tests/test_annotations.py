"""Tests for the headless annotation merge (``map_data.annotations``)."""

import copy
import json

import numpy as np
import pytest
import utm
from conftest import STROMOVKA_FIXTURE
from shapely.geometry import LineString

from map_data.annotations import (
    NO_ANNOTATIONS,
    annotation_path_for,
    apply_store,
    apply_tag_overrides,
    apply_way_and_tag_edits,
    apply_way_edits,
    load_mapdata_with_annotations,
)
from map_data.edits import load_annotations
from map_data.map_data import MapData
from map_data.pathsolver.graph_planner import GraphPlanner
from map_data.pathsolver.route import RoutePlanningError, plan_route
from map_data.traversability import TraversabilityRules, load_traversability
from map_data.utils.way import NON_ROUTABLE_HIGHWAY_VALUES, Way


def _latlon(lat0, lon0, dx, dy):
    e0, n0, zn, zl = utm.from_latlon(lat0, lon0)
    return utm.to_latlon(e0 + dx, n0 + dy, zn, zl)


def test_annotation_path_for():
    assert annotation_path_for("/x/y/stromovka.mapdata").name == "stromovka.annotations.json"


def test_load_without_store_is_plain_map(footway_network_mapdata):
    path, _, _ = footway_network_mapdata
    md, store = load_mapdata_with_annotations(path)
    assert isinstance(md, MapData)
    assert store == {"version": 1, "annotations": []}
    assert len(md.footways_list) == 3


def test_unreadable_store_is_logged_and_ignored(footway_network_mapdata, caplog):
    path, _, _ = footway_network_mapdata
    ann = annotation_path_for(path)
    ann.write_text("{not json")
    md, store = load_mapdata_with_annotations(path)
    assert store == {"version": 1, "annotations": []}
    assert len(md.footways_list) == 3
    assert "unreadable annotation store" in caplog.text
    assert ann.read_text() == "{not json"


def test_store_log_counts_the_drawn_annotations(footway_network_mapdata, caplog):
    path, _, _ = footway_network_mapdata
    store = {"version": 1, "annotations": [], "deleted_ways": [{"id": 1, "category": "footway"}]}
    annotation_path_for(path).write_text(json.dumps(store))
    with caplog.at_level("INFO", logger="map_data.annotations"):
        load_mapdata_with_annotations(path)
    assert "(0 drawn annotations)" in caplog.text


def test_annotated_path_bridges_a_gap(footway_network_mapdata):
    """
    A drawn path from node 103 (200,0) to node 201 (400,0) connects the two
    components, so a graph route that was unreachable becomes plannable and
    a crossroad appears where the annotation meets the network.
    """
    path, lat0, lon0 = footway_network_mapdata
    a = _latlon(lat0, lon0, 200.0, 0.0)
    b = _latlon(lat0, lon0, 400.0, 0.0)
    store = {
        "version": 1,
        "annotations": [
            {
                "id": "ann-1",
                "type": "path",
                "geometry": {"type": "LineString", "coordinates": [[a[1], a[0]], [b[1], b[0]]]},
                "properties": {"highway": "footway", "width": 2.0},
            }
        ],
    }
    annotation_path_for(path).write_text(json.dumps(store))

    md, loaded = load_mapdata_with_annotations(path)
    assert loaded["annotations"][0]["id"] == "ann-1"
    assert len(md.footways_list) == 4
    ann = [w for w in md.footways_list if isinstance(w.id, int) and w.id < 0]
    # Its own synthetic nodes, joined to the network by the nodes it ends on.
    assert len(ann) == 1
    assert ann[0].nodes[0] == 103
    assert ann[0].nodes[-1] == 201
    assert all(n < 0 for n in ann[0].nodes[1:-1])
    assert any(w.tags.get("type") == "annotation_intersection" for w in md.crossroads_list), (
        "the annotated path should create crossroads where it touches the network"
    )

    start, goal = _latlon(lat0, lon0, 0.0, 0.0), _latlon(lat0, lon0, 450.0, 0.0)
    res = plan_route(md, [start, goal])
    assert res.length_m == pytest.approx(450.0, abs=10.0)


def test_loader_keeps_annotation_crossroads_after_traversability(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    a = _latlon(lat0, lon0, 200.0, 0.0)
    b = _latlon(lat0, lon0, 400.0, 0.0)
    store = {
        "version": 1,
        "annotations": [
            {
                "id": "ann-1",
                "type": "path",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[a[1], a[0]], [b[1], b[0]]],
                },
                "properties": {"highway": "footway", "width": 2.0},
            }
        ],
    }
    annotation_path_for(path).write_text(json.dumps(store))

    md, _ = load_mapdata_with_annotations(path)

    assert any(w.tags.get("type") == "annotation_intersection" for w in md.crossroads_list)


def test_centre_line_from_projected_points_matches_the_per_node_one(footway_network_mapdata):
    path, _, _ = footway_network_mapdata
    md = MapData.load(str(path))
    xy = {n: p.ravel()[:2] for n, p in md.get_points().items()}
    way = md.footways_list[0]  # buffered, so rebuilt from its nodes

    assert md.centre_line(way, xy).equals_exact(md.centre_line(way), 1e-6)
    assert md.centre_line(way, {}) is None


def test_deleted_way_is_removed(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    annotation_path_for(path).write_text(
        json.dumps({"version": 1, "annotations": [], "deleted_ways": [{"id": 2}]})
    )
    md, _ = load_mapdata_with_annotations(path)
    assert [w.id for w in md.footways_list] == [1, 3]
    with pytest.raises(RoutePlanningError) as e:
        plan_route(
            md,
            [_latlon(lat0, lon0, 0.0, 0.0), _latlon(lat0, lon0, 100.0, 95.0)],
            max_snap_distance=50.0,
        )
    assert e.value.reason == "snap_too_far"  # the branch to node 104 is gone


def test_tag_override_moves_a_footway_to_roads(footway_network_mapdata):
    path, _, _ = footway_network_mapdata
    annotation_path_for(path).write_text(
        json.dumps(
            {"version": 1, "annotations": [], "tag_overrides": {"3": {"highway": "residential"}}}
        )
    )
    md, _ = load_mapdata_with_annotations(path)
    assert [w.id for w in md.footways_list] == [1, 2]
    assert [w.id for w in md.roads_list] == [3]


def test_tag_override_applies_before_traversability(footway_network_mapdata):
    path, _, _ = footway_network_mapdata
    annotation_path_for(path).write_text(
        json.dumps({"version": 1, "annotations": [], "tag_overrides": {"2": {"surface": "grass"}}})
    )

    md, _ = load_mapdata_with_annotations(path, traversability=_grass_rules())

    assert [w.id for w in md.footways_list] == [1, 3]


# ── excluded way types ─────────────────────────────────────────────────────


def _add_stairway(md, lat0, lon0):
    """
    A ``highway=steps`` way (105 -> 101 -> 106) crossing way 1 at its end node
    101, which turns that node into a crossroad.
    """
    e0, n0, zn, zl = utm.from_latlon(lat0, lon0)
    for nid, dy in ((105, -50.0), (106, 50.0)):
        lat, lon = utm.to_latlon(e0, n0 + dy, zn, zl)
        md.nodes_cache[nid] = {"lat": lat, "lon": lon, "tags": {}}
    md.footways_list.append(
        Way(
            id=4,
            nodes=[105, 101, 106],
            tags={"highway": "steps"},
            line=LineString([(e0, n0 - 50.0), (e0, n0), (e0, n0 + 50.0)]).buffer(1.0),
        )
    )
    md.crossroads_list = md.parse_intersections({w.id: w for w in md.footways_list})


def test_exclude_ways_removes_stairs_and_their_crossroads(footway_network_mapdata, tmp_path):
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    _add_stairway(md, lat0, lon0)
    n_crossroads = len(md.crossroads_list)

    removed = md.apply_traversability(TraversabilityRules().extend({"steps"}))

    assert removed == 1
    assert [w.id for w in md.footways_list] == [1, 2, 3]
    # node 103 was a junction only because the stairway ended on it
    assert len(md.crossroads_list) < n_crossroads


def test_exclude_ways_empty_set_is_a_noop(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    _add_stairway(md, lat0, lon0)

    assert md.apply_traversability(TraversabilityRules().extend(())) == 0
    assert len(md.footways_list) == 4


def test_loader_excludes_stairs_by_default(footway_network_mapdata):
    """
    ``MapData.load`` stays raw (the viewer must still show the stairs); the
    planner's loader drops them.
    """
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    _add_stairway(md, lat0, lon0)
    md.save(str(path))

    assert len(MapData.load(str(path)).footways_list) == 4
    assert len(load_mapdata_with_annotations(path)[0].footways_list) == 3
    # The default rule file also refuses stairs, so both switches have to be off.
    kept = load_mapdata_with_annotations(
        path, exclude_highway=(), traversability=TraversabilityRules()
    )[0]
    assert len(kept.footways_list) == 4


def test_exclude_ways_on_the_stromovka_map():
    md = MapData.load(str(STROMOVKA_FIXTURE))
    n_crossroads = len(md.crossroads_list)

    removed = md.apply_traversability(TraversabilityRules().extend({"steps"}))

    assert removed == 7  # the stairways of the fixture
    assert not any(w.tags.get("highway") == "steps" for w in md.footways_list)
    assert len(md.crossroads_list) < n_crossroads


# ── traversability rules ───────────────────────────────────────────────────


def _add_grass_way(md, lat0, lon0):
    """
    A ``surface=grass`` footway (107 -> 103 -> 108) crossing way 1 at its end
    node 103, which turns that node into a crossroad.
    """
    e0, n0, zn, zl = utm.from_latlon(lat0, lon0)
    for nid, dy in ((107, -60.0), (108, 60.0)):
        lat, lon = utm.to_latlon(e0 + 200.0, n0 + dy, zn, zl)
        md.nodes_cache[nid] = {"lat": lat, "lon": lon, "tags": {}}
    md.footways_list.append(
        Way(
            id=5,
            nodes=[107, 103, 108],
            tags={"highway": "footway", "surface": "grass"},
            line=LineString(
                [(e0 + 200.0, n0 - 60.0), (e0 + 200.0, n0), (e0 + 200.0, n0 + 60.0)]
            ).buffer(1.0),
        )
    )
    md.crossroads_list = md.parse_intersections({w.id: w for w in md.footways_list})


def _grass_rules():
    return TraversabilityRules.from_dict(
        {"rules": [{"match": {"surface": "grass"}, "traversable": False, "reason": "soft"}]},
        source="test",
    )


def test_apply_traversability_removes_a_grass_way(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    _add_grass_way(md, lat0, lon0)

    removed = md.apply_traversability(_grass_rules())

    assert removed == 1
    assert [w.id for w in md.footways_list] == [1, 2, 3]
    assert md.traversability_removed == {"soft": 1}


def test_apply_traversability_recomputes_the_crossroads(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    plain_crossroads = len(md.crossroads_list)
    _add_grass_way(md, lat0, lon0)
    assert len(md.crossroads_list) > plain_crossroads  # node 103 became a junction

    md.apply_traversability(_grass_rules())

    assert len(md.crossroads_list) == plain_crossroads


def test_apply_traversability_keeps_annotation_crossroads(footway_network_mapdata):
    path, _, _ = footway_network_mapdata
    md = MapData.load(str(path))
    ann = Way(
        id=-1,
        is_area=True,
        nodes=[],
        tags={"type": "annotation_intersection", "count": "2"},
        line=LineString([(0, 0), (1, 1)]).buffer(1.5),
    )
    md.crossroads_list = [ann]

    md.apply_traversability(_grass_rules())

    assert ann in md.crossroads_list


@pytest.mark.parametrize(
    "store",
    [
        {"deleted_ways": [{"id": 3}]},
        {"node_position_overrides": {"3": {"202": {"lat": 50.0, "lon": 14.01}}}},
        {"tag_overrides": {"3": {"surface": "gravel"}}},
    ],
    ids=["deleted way", "moved node", "tag override"],
)
def test_way_edits_keep_annotation_crossroads(footway_network_mapdata, store):
    path, _, _ = footway_network_mapdata
    md = MapData.load(str(path))
    ann = Way(
        id=-1,
        is_area=True,
        nodes=[],
        tags={"type": "annotation_intersection", "count": "2"},
        line=LineString([(0, 0), (1, 1)]).buffer(1.5),
    )
    md.crossroads_list.append(ann)

    assert ann in apply_store(md, {"version": 1, **store}).crossroads_list


def test_apply_traversability_without_rules_is_a_noop(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    _add_grass_way(md, lat0, lon0)

    assert md.apply_traversability(TraversabilityRules()) == 0
    assert len(md.footways_list) == 4


def test_loader_applies_the_rules_it_is_given(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    _add_grass_way(md, lat0, lon0)
    md.save(str(path))

    kept = load_mapdata_with_annotations(path, traversability=TraversabilityRules())[0]
    filtered = load_mapdata_with_annotations(path, traversability=_grass_rules())[0]

    assert len(kept.footways_list) == 4
    assert [w.id for w in filtered.footways_list] == [1, 2, 3]


def test_loader_reads_a_rule_file(footway_network_mapdata, tmp_path):
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    _add_grass_way(md, lat0, lon0)
    md.save(str(path))
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(
        "rules:\n  - match: {surface: grass}\n    traversable: false\n    reason: soft\n"
    )

    md, _ = load_mapdata_with_annotations(path, traversability=rules_file)

    assert [w.id for w in md.footways_list] == [1, 2, 3]


def test_loader_folds_exclude_highway_into_the_rules(footway_network_mapdata):
    """Both switches are applied at once, whichever way the caller uses."""
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    _add_stairway(md, lat0, lon0)
    _add_grass_way(md, lat0, lon0)
    md.save(str(path))

    md, _ = load_mapdata_with_annotations(
        path, exclude_highway=("steps",), traversability=_grass_rules()
    )

    assert [w.id for w in md.footways_list] == [1, 2, 3]


def _plan_with_store(path, lat0, lon0, store, start, goal):
    annotation_path_for(path).write_text(json.dumps({"version": 1, "annotations": [], **store}))
    md, _ = load_mapdata_with_annotations(path)
    return plan_route(md, [_latlon(lat0, lon0, *start), _latlon(lat0, lon0, *goal)])


def test_moved_node_is_where_the_planner_routes(footway_network_mapdata):
    """Node 103 dragged from (200,0) to (200,60): the route has to reach it there."""
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, 200.0, 60.0)
    store = {"node_position_overrides": {"1": {"103": {"lat": lat, "lon": lon}}}}
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (200.0, 60.0))
    assert res.length_m == pytest.approx(100.0 + (100.0**2 + 60.0**2) ** 0.5, abs=5.0)


def test_added_node_is_routable(footway_network_mapdata):
    """A node inserted after 101 at (50,30) bends way 1 through it on the way to 102."""
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, 50.0, 30.0)
    store = {"added_nodes": [{"id": -1, "way_id": 1, "after_node_id": 101, "lat": lat, "lon": lon}]}
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (200.0, 0.0))
    assert res.length_m == pytest.approx(2 * (50.0**2 + 30.0**2) ** 0.5 + 100.0, abs=5.0)


def test_detached_split_disconnects_the_segments(footway_network_mapdata):
    """Way 1 split at 102 with the far end detached: 103 is unreachable from 101."""
    path, lat0, lon0 = footway_network_mapdata
    split = {"split_ways": {"1": [102]}}
    detached = {**split, "detached_nodes": [{"way_id": 1, "node_id": 102, "id": -1}]}

    res = _plan_with_store(path, lat0, lon0, split, (0.0, 0.0), (200.0, 0.0))
    assert res.length_m == pytest.approx(200.0, abs=5.0), "a plain split stays connected"

    with pytest.raises(RoutePlanningError):
        _plan_with_store(path, lat0, lon0, detached, (0.0, 0.0), (200.0, 0.0))


def test_detached_end_moves_on_its_own(footway_network_mapdata):
    """Dragging the detached copy of 102 to (130,0) leaves 102 itself where it was."""
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, 130.0, 0.0)
    store = {
        "split_ways": {"1": [102]},
        "detached_nodes": [{"way_id": 1, "node_id": 102, "id": -1}],
        "node_position_overrides": {"1": {"-1": {"lat": lat, "lon": lon}}},
    }
    res = _plan_with_store(path, lat0, lon0, store, (200.0, 0.0), (130.0, 0.0))
    assert res.length_m == pytest.approx(70.0, abs=5.0)
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (100.0, 100.0))
    assert res.length_m == pytest.approx(200.0, abs=5.0)


def test_moving_a_shared_node_in_one_way_detaches_that_way(footway_network_mapdata):
    """Junction 102 dragged to (100,40) in way 2 only: way 1 stays put, the junction is gone."""
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, 100.0, 40.0)
    store = {"node_position_overrides": {"2": {"102": {"lat": lat, "lon": lon}}}}
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (200.0, 0.0))
    assert res.length_m == pytest.approx(200.0, abs=5.0), "way 1 must not follow way 2's move"

    md, _ = load_mapdata_with_annotations(path)
    way1, way2 = md.footways_list[:2]
    assert way1.nodes == [101, 102, 103]
    assert way2.nodes[0] < 0
    assert way2.nodes[1] == 104
    assert md.nodes_cache[way2.nodes[0]]["lat"] == pytest.approx(lat)
    assert md.crossroads_list == []
    with pytest.raises(RoutePlanningError):
        plan_route(
            md,
            [_latlon(lat0, lon0, 0.0, 0.0), _latlon(lat0, lon0, 100.0, 100.0)],
            max_snap_distance=5.0,
        )


def test_shared_node_moved_in_both_ways_honours_both(footway_network_mapdata):
    """102 moved to (100,-30) in way 1 and (100,40) in way 2: neither override is dropped."""
    path, lat0, lon0 = footway_network_mapdata
    p1, p2 = _latlon(lat0, lon0, 100.0, -30.0), _latlon(lat0, lon0, 100.0, 40.0)
    store = {
        "node_position_overrides": {
            "1": {"102": {"lat": p1[0], "lon": p1[1]}},
            "2": {"102": {"lat": p2[0], "lon": p2[1]}},
        }
    }
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (200.0, 0.0))
    assert res.length_m == pytest.approx(2 * (100.0**2 + 30.0**2) ** 0.5, abs=5.0)
    res = _plan_with_store(path, lat0, lon0, store, (100.0, 40.0), (100.0, 100.0))
    assert res.length_m == pytest.approx(60.0, abs=5.0)


def test_shared_node_moved_to_one_spot_in_every_way_stays_a_junction(footway_network_mapdata):
    """102 moved to (100,30) in way 1 and in way 2: the junction moved, it was not pulled apart."""
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, 100.0, 30.0)
    pos = {"102": {"lat": lat, "lon": lon}}
    store = {"node_position_overrides": {"1": pos, "2": pos}}
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (100.0, 100.0))
    assert res.length_m == pytest.approx((100.0**2 + 30.0**2) ** 0.5 + 70.0, abs=5.0)
    md, _ = load_mapdata_with_annotations(path)
    assert md.footways_list[0].nodes == [101, 102, 103]
    assert md.footways_list[1].nodes == [102, 104]


def test_a_move_in_one_way_does_not_redraw_the_others(footway_network_mapdata):
    """
    102 moved in way 2 while way 1 loses node 103: way 1 is rebuilt, and must be rebuilt
    through 102 where way 1 has it, not where way 2 put it.
    """
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, 100.0, 40.0)
    store = {
        "node_position_overrides": {"2": {"102": {"lat": lat, "lon": lon}}},
        "deleted_nodes": [{"way_id": 1, "node_id": 103}],
    }
    _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (100.0, 0.0))
    md, _ = load_mapdata_with_annotations(path)
    _e0, n0, _, _ = utm.from_latlon(lat0, lon0)
    assert md.footways_list[0].line.bounds[3] - n0 < 2.0, "way 1 bent towards way 2's move"


def test_a_move_recorded_on_a_deleted_way_moves_nothing(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, 100.0, 40.0)
    store = {
        "node_position_overrides": {"2": {"102": {"lat": lat, "lon": lon}}},
        "deleted_ways": [{"id": 2}],
    }
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (200.0, 0.0))
    assert res.length_m == pytest.approx(200.0, abs=1.0)


@pytest.mark.parametrize(
    ("way", "node", "to", "start", "goal", "length", "joined_at"),
    [
        # free end of way 2 dropped on the middle of way 3's edge: a new node on that edge
        ("2", 104, (450.0, 0.0), (100.0, 0.0), (500.0, 0.0), 400.0, None),
        # free end of way 1 dropped 1 m from node 201: joined at that node
        ("1", 103, (399.0, 0.0), (0.0, 0.0), (500.0, 0.0), 500.0, 201),
        # junction end of way 2 slid along way 1: detached from 102, joined again at (150,0)
        ("2", 102, (150.0, 0.0), (0.0, 0.0), (100.0, 100.0), 150.0 + 111.8, None),
    ],
)
def test_moved_end_node_joins_the_way_it_is_dropped_on(
    footway_network_mapdata, way, node, to, start, goal, length, joined_at
):
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, *to)
    store = {"node_position_overrides": {way: {str(node): {"lat": lat, "lon": lon}}}}
    res = _plan_with_store(path, lat0, lon0, store, start, goal)
    assert res.length_m == pytest.approx(length, abs=5.0)

    md, _ = load_mapdata_with_annotations(path)
    moved = next(w for w in md.footways_list if str(w.id) == way)
    junction = moved.nodes[0] if node == 102 else moved.nodes[-1]
    assert junction == joined_at if joined_at else junction < 0
    assert sum(junction in w.nodes for w in md.footways_list) == 2, "a node of both ways"
    # a real node: the junction is still there after an export
    exported = path.with_name("exported.mapdata")
    md.save(str(exported))
    md2, _ = load_mapdata_with_annotations(exported, NO_ANNOTATIONS)
    res = plan_route(md2, [_latlon(lat0, lon0, *start), _latlon(lat0, lon0, *goal)])
    assert res.length_m == pytest.approx(length, abs=5.0)


def test_moved_end_node_out_of_reach_stays_loose(footway_network_mapdata):
    """6 m from way 3 is not on it (JOIN_DISTANCE_M is 5)."""
    path, lat0, lon0 = footway_network_mapdata
    lat, lon = _latlon(lat0, lon0, 450.0, 6.0)
    store = {"node_position_overrides": {"2": {"104": {"lat": lat, "lon": lon}}}}
    with pytest.raises(RoutePlanningError):
        _plan_with_store(path, lat0, lon0, store, (100.0, 0.0), (500.0, 0.0))


def _path_annotation(lat0, lon0, points, ann_id="ann-1"):
    coords = [list(_latlon(lat0, lon0, *p))[::-1] for p in points]
    return {
        "id": ann_id,
        "type": "path",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": {"highway": "footway"},
    }


def test_segment_node_deletion_applies_to_that_segment_only(footway_network_mapdata):
    """Way 1 split at 102; 101 deleted from segment 1:1 (no-op) and 103 from 1:1 (drops it)."""
    path, lat0, lon0 = footway_network_mapdata
    store = {
        "split_ways": {"1": [102]},
        "deleted_nodes": [{"way_id": "1:1", "node_id": 101}, {"way_id": "1:1", "node_id": 103}],
    }
    annotation_path_for(path).write_text(json.dumps(store))
    md, _ = load_mapdata_with_annotations(path)
    assert {w.id: w.nodes for w in md.footways_list if str(w.id).startswith("1")} == {
        "1:0": [101, 102]
    }
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (100.0, 0.0))
    assert res.length_m == pytest.approx(100.0, abs=5.0)
    with pytest.raises(RoutePlanningError):
        _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (200.0, 0.0))


def test_drawn_obstacle_is_a_barrier_the_grid_planner_avoids(footway_network_mapdata):
    """A wall drawn off the ways at x=150: the A* route across the grass goes around it."""
    path, lat0, lon0 = footway_network_mapdata
    corners = [(145.0, 35.0), (155.0, 35.0), (155.0, 65.0), (145.0, 65.0), (145.0, 35.0)]
    ring = [list(_latlon(lat0, lon0, *p))[::-1] for p in corners]
    obstacle = {"id": "ann-1", "geometry": {"type": "Polygon", "coordinates": [ring]}}
    store = {"annotations": [obstacle]}
    annotation_path_for(path).write_text(json.dumps(store))

    md, _ = load_mapdata_with_annotations(path)
    [wall] = [w for w in md.barriers_list if w.tags.get("barrier") == "wall"]
    assert wall.line.geom_type == "Polygon"
    assert wall.id < 0
    start, goal = _latlon(lat0, lon0, 120.0, 50.0), _latlon(lat0, lon0, 180.0, 50.0)
    res = plan_route(md, [start, goal], algorithm="astar", cell_size=1.0)
    assert not LineString(res.utm[:, :2]).intersects(wall.line)
    assert res.length_m > 65.0


def test_drawn_path_joins_the_way_it_crosses(footway_network_mapdata):
    """Drawn across way 1 at (150,0), both ends 50 m away: the crossing is the junction."""
    path, lat0, lon0 = footway_network_mapdata
    store = {"annotations": [_path_annotation(lat0, lon0, [(150.0, -50.0), (150.0, 50.0)])]}
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (150.0, 50.0))
    assert res.length_m == pytest.approx(200.0, abs=5.0)
    md, _ = load_mapdata_with_annotations(path)
    assert len(md.crossroads_list) == 2, "the crossing is listed once, not per detector"
    planner = GraphPlanner(md)
    assert not [n for n in planner.graph if n <= -2000000], "nothing left for the planner to stitch"


def test_way_ending_on_a_drawn_path_joins_it(footway_network_mapdata):
    """Way 1 ends at (200,0), in the middle of a path drawn from (200,-50) to (200,50)."""
    path, lat0, lon0 = footway_network_mapdata
    store = {"annotations": [_path_annotation(lat0, lon0, [(200.0, -50.0), (200.0, 50.0)])]}
    res = _plan_with_store(path, lat0, lon0, store, (0.0, 0.0), (200.0, 50.0))
    assert res.length_m == pytest.approx(250.0, abs=5.0)


def test_relation_chain_with_a_negative_id_is_not_a_drawn_path():
    """
    A merged relation chain (negative id, like a drawn path) crossed by a bridge with no
    shared node: only paths drawn in the store are junctioned at their crossings.
    """
    e0, n0, zn, zl = utm.from_latlon(50.0, 14.0)
    md = MapData([np.array([[e0 - 50, n0 - 50], [e0 + 150, n0 + 150]]), int(zn), zl], "array")
    pts = {1: (0, 0), 2: (100, 0), 3: (100, 100), 4: (0, 100), 11: (50, -20), 12: (50, 20)}
    md.nodes_cache = {
        nid: dict(zip(("lat", "lon"), utm.to_latlon(e0 + x, n0 + y, zn, zl), strict=True), tags={})
        for nid, (x, y) in pts.items()
    }
    for way_id, nodes, tags in (
        (-1, [1, 2, 3, 4, 1], {"highway": "pedestrian", "area": "yes"}),
        (500, [11, 12], {"highway": "footway", "bridge": "yes", "layer": "1"}),
    ):
        line = LineString([(e0 + pts[n][0], n0 + pts[n][1]) for n in nodes])
        md.footways_list.append(Way(id=way_id, nodes=nodes, tags=tags, line=line.buffer(1.0)))

    merged = apply_store(md, {"version": 1, "annotations": []})

    assert {w.id: w.nodes for w in merged.footways_list} == {-1: [1, 2, 3, 4, 1], 500: [11, 12]}


def test_drawn_path_baked_into_an_export_survives_a_split_and_a_new_path(footway_network_mapdata):
    """
    On an exported map the drawn path is a way of its own: splitting it must not cut it
    off the network, and a path drawn afterwards must not reuse its id.
    """
    path, lat0, lon0 = footway_network_mapdata
    bridge = _path_annotation(lat0, lon0, [(200.0, 0.0), (300.0, 0.0), (400.0, 0.0)])
    _plan_with_store(path, lat0, lon0, {"annotations": [bridge]}, (0.0, 0.0), (500.0, 0.0))
    md, _ = load_mapdata_with_annotations(path)
    exported = path.with_name("exported.mapdata")
    md.save(str(exported))
    baked = next(w for w in md.footways_list if w.id == -1)

    store = {
        "split_ways": {"-1": [baked.nodes[2]]},
        "annotations": [_path_annotation(lat0, lon0, [(500.0, 0.0), (500.0, 50.0)], "ann-2")],
    }
    res = _plan_with_store(exported, lat0, lon0, store, (0.0, 0.0), (500.0, 50.0))
    assert res.length_m == pytest.approx(550.0, abs=5.0)
    md2, _ = load_mapdata_with_annotations(exported)
    assert sorted(str(w.id) for w in md2.footways_list if str(w.id).startswith("-")) == [
        "-1:0",
        "-1:1",
        "-2",
    ]


def test_shipped_rules_on_the_stromovka_map():
    """
    Ways the shipped rules remove from Stromovka, counted by reason as the node
    logs them, so a rule that silently stops matching (an OSM retag, a typo)
    shows up here.
    """
    md = MapData.load(str(STROMOVKA_FIXTURE))
    rules = load_traversability()

    counts: dict[str, int] = {}
    for way in md.footways_list + md.roads_list:
        verdict = rules.evaluate(way.tags)
        if not verdict.traversable:
            counts[verdict.reason] = counts.get(verdict.reason, 0) + 1

    assert counts == {"stairs": 7, "soft surface": 2, "bridge": 2, "rough surface": 1}


#: Start/goal of a route the robot drove in Stromovka, and the start of a second one with a
#: goal inside the fixture (first and last points of the recorded mission GPX files).
FIELD_ROUTES = {
    "route_20260908-103357": (
        (50.104521772138874, 14.428430322399514),
        (50.10675190261408, 14.425881099968743),
    ),
    "route_20260908-105547": (
        (50.10674062206266, 14.42576494185599),
        (50.10518, 14.42189),
    ),
}
#: A rule that lengthens a driven route by more than this is not shipped enabled.
MAX_DETOUR_FACTOR = 1.3


def _plan_field_routes(rules, **kwargs):
    """``{name: length_m}`` for :data:`FIELD_ROUTES` on the Stromovka map."""
    md, _ = load_mapdata_with_annotations(STROMOVKA_FIXTURE, NO_ANNOTATIONS, traversability=rules)
    return {
        name: plan_route(
            md,
            [start, goal],
            keep_start=True,
            keep_goal=True,
            spacing=3.0,
            traversability=rules,
            **kwargs,
        ).length_m
        for name, (start, goal) in FIELD_ROUTES.items()
    }


def test_shipped_rules_keep_the_driven_routes_plannable():
    """
    The shipped rules do not cut Stromovka in two: both field routes plan, and
    neither grows past MAX_DETOUR_FACTOR times the plain shortest path (why the
    ``tunnel`` rule is shipped commented out).
    """
    plain = _plan_field_routes(TraversabilityRules(), highway_costs={}, surface_costs={})
    shipped = _plan_field_routes(load_traversability())

    for name, length in shipped.items():
        assert length > 0
        assert length <= MAX_DETOUR_FACTOR * plain[name], (
            f"{name}: {length:.0f} m with the shipped rules, {plain[name]:.0f} m without"
        )


# ── apply_store copies, it does not deep-copy ──────────────────────────────


def _snapshot(md):
    """Everything about *md* the annotation passes could plausibly clobber."""
    return (
        [str(w.id) for w in md.roads_list],
        [str(w.id) for w in md.footways_list],
        [str(w.id) for w in md.barriers_list],
        [dict(w.tags or {}) for w in md.footways_list + md.roads_list + md.barriers_list],
        [len(w.nodes) for w in md.footways_list + md.roads_list],
        sorted(md.nodes_cache),
        len(md.crossroads_list),
    )


def test_apply_store_leaves_the_original_map_untouched():
    """
    ``apply_store`` shallow-copies, yet the caller's ``MapData`` and its ``Way``
    objects come out of a merge exactly as they went in.
    """
    md = MapData.load(str(STROMOVKA_FIXTURE))
    store = load_annotations(str(annotation_path_for(STROMOVKA_FIXTURE)))
    assert store["deleted_ways"], "expected the shipped store to delete ways"
    # The shipped store has no tag overrides; retag a surviving way so that pass runs too.
    deleted = {str(d["id"]) for d in store["deleted_ways"]}
    victim = next(w for w in md.footways_list if str(w.id) not in deleted)
    store["tag_overrides"] = {str(victim.id): {"highway": "steps", "surface": "gravel"}}

    before = copy.deepcopy(_snapshot(md))
    victim_tags = copy.deepcopy(victim.tags)

    merged = apply_store(md, store)

    assert _snapshot(md) == before
    assert any(w is victim for w in md.footways_list)
    assert victim.tags == victim_tags

    # ... and the merge did happen.
    assert len(merged.footways_list) < len(md.footways_list)
    overridden = [
        w
        for w in merged.footways_list + merged.roads_list
        if str(w.id).split(":")[0] == str(victim.id)
    ]
    assert overridden
    assert all(w.tags["surface"] == "gravel" for w in overridden)
    assert sorted(merged.nodes_cache) != before[5]  # annotation/added nodes

    # No state leaks into the original, so a second merge gives the same map.
    assert _snapshot(apply_store(md, store)) == _snapshot(merged)


def test_way_and_tag_edits_recompute_the_crossroads_once(monkeypatch):
    md = MapData.load(str(STROMOVKA_FIXTURE))
    store = load_annotations(str(annotation_path_for(STROMOVKA_FIXTURE)))
    deleted = {str(d["id"]) for d in store["deleted_ways"]}
    victim = next(w for w in md.footways_list if str(w.id) not in deleted)
    store["tag_overrides"] = {str(victim.id): {"highway": "residential"}}

    separate = copy.copy(md)
    apply_way_edits(separate, store)
    apply_tag_overrides(separate, store)

    calls = []
    original = MapData.recompute_crossroads
    monkeypatch.setattr(
        MapData, "recompute_crossroads", lambda self: (calls.append(1), original(self))[1]
    )
    together = copy.copy(md)
    apply_way_and_tag_edits(together, store)

    assert len(calls) == 1
    assert [str(w.id) for w in together.crossroads_list] == [
        str(w.id) for w in separate.crossroads_list
    ]
    assert [w.line.wkb for w in together.crossroads_list] == [
        w.line.wkb for w in separate.crossroads_list
    ]


def test_loader_recomputes_the_crossroads_once(monkeypatch, tmp_path):
    """
    The passes of a load each recomputed the crossroads, throwing away the last
    pass's; one recompute at the end gives the crossroads the passes did.
    """
    md = MapData.load(str(STROMOVKA_FIXTURE))
    store = load_annotations(str(annotation_path_for(STROMOVKA_FIXTURE)))
    deleted = {str(d["id"]) for d in store["deleted_ways"]}
    victim = next(w for w in md.footways_list if str(w.id) not in deleted)
    store["tag_overrides"] = {str(victim.id): {"highway": "steps"}}
    a = md.nodes_cache[md.footways_list[0].nodes[0]]
    b = md.nodes_cache[md.footways_list[-1].nodes[-1]]
    store["annotations"] = [
        {
            "id": "ann-1",
            "type": "path",
            "geometry": {
                "type": "LineString",
                "coordinates": [[a["lon"], a["lat"]], [b["lon"], b["lat"]]],
            },
            "properties": {"highway": "footway", "width": 2.0},
        }
    ]
    store_path = tmp_path / "store.json"
    store_path.write_text(json.dumps(store))

    # Every pass recomputing on its own, as apply_store and apply_traversability do by default.
    expected = apply_store(md, store)
    expected.apply_traversability(load_traversability(None).extend(NON_ROUTABLE_HIGHWAY_VALUES))

    calls = []
    original = MapData.recompute_crossroads
    monkeypatch.setattr(
        MapData, "recompute_crossroads", lambda self: (calls.append(1), original(self))[1]
    )
    loaded, _ = load_mapdata_with_annotations(STROMOVKA_FIXTURE, store_path)

    assert len(calls) == 1
    assert any(c.tags.get("type") == "annotation_intersection" for c in loaded.crossroads_list)
    assert [(str(c.id), c.line.wkb) for c in loaded.crossroads_list] == [
        (str(c.id), c.line.wkb) for c in expected.crossroads_list
    ]
