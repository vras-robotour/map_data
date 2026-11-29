import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from map_data.pathsolver.graph_planner import GraphPlanner
from map_data.traversability import TraversabilityRules
from map_data.utils.way import Way


def _make_node(x: float, y: float) -> np.ndarray:
    return np.array([x, y, 0.0]).reshape(3, 1)


class MockMapData:
    def __init__(self, footways, nodes_coords, roads=None):
        self.footways_list = footways
        self.roads_list = roads or []
        self._nodes_coords = nodes_coords  # {id: (x, y)}

    def get_points(self):
        return {nid: _make_node(x, y) for nid, (x, y) in self._nodes_coords.items()}


def _make_footway(way_id, node_ids, nodes_coords, highway="footway"):
    coords = [nodes_coords[nid] for nid in node_ids]
    return Way(
        id=way_id,
        nodes=list(node_ids),
        tags={"highway": highway},
        line=LineString(coords),
    )


def _stairs_shortcut_map():
    """
    Two parallel footways joined by a 10 m ``highway=steps`` way and by a 61 m
    footway detour. The stairs make the shortest route (50 m); avoiding them
    costs the detour.
    """
    nodes_coords = {
        100: (0.0, 0.0),
        101: (20.0, 0.0),
        200: (0.0, 10.0),
        201: (20.0, 10.0),
        300: (-30.0, 5.0),
    }
    ways = [
        _make_footway(1, [100, 101], nodes_coords),
        _make_footway(2, [200, 201], nodes_coords),
        _make_footway(3, [101, 201], nodes_coords, highway="steps"),
        _make_footway(4, [100, 300, 200], nodes_coords),
    ]
    return MockMapData(ways, nodes_coords)


def test_graph_planner_simple_path():
    """
    Straight three-node footway: plan from one end to the other.
    """
    nodes_coords = {100: (0.0, 0.0), 101: (10.0, 0.0), 102: (20.0, 0.0)}
    way = _make_footway(1, [100, 101, 102], nodes_coords)
    md = MockMapData([way], nodes_coords)
    planner = GraphPlanner(md)

    result = planner.plan(np.array([[0.0, 0.0], [20.0, 0.0]]))

    assert not isinstance(result, bool), "Expected a path, not False"
    assert len(result) >= 2
    assert result[0][0] == pytest.approx(0.0, abs=1.5)
    assert result[-1][0] == pytest.approx(20.0, abs=1.5)


def test_graph_planner_disjoint_network():
    """
    Two disconnected footway segments: no path should be found.
    """
    nodes_coords = {
        100: (0.0, 0.0),
        101: (5.0, 0.0),
        200: (50.0, 0.0),
        201: (55.0, 0.0),
    }
    way_a = _make_footway(1, [100, 101], nodes_coords)
    way_b = _make_footway(2, [200, 201], nodes_coords)
    md = MockMapData([way_a, way_b], nodes_coords)
    planner = GraphPlanner(md)

    result = planner.plan(np.array([[0.0, 0.0], [55.0, 0.0]]))

    assert result is None


def test_graph_planner_same_edge():
    """
    Start and goal both snap to the same edge: direct connection is added.
    """
    nodes_coords = {100: (0.0, 0.0), 101: (10.0, 0.0)}
    way = _make_footway(1, [100, 101], nodes_coords)
    md = MockMapData([way], nodes_coords)
    planner = GraphPlanner(md)

    result = planner.plan(np.array([[2.0, 0.0], [8.0, 0.0]]))

    assert not isinstance(result, bool), "Expected a path, not False"
    assert len(result) >= 2
    # Path stays near y=0 (on the edge)
    for pt in result:
        assert abs(pt[1]) < 1.0


# ── annotation splicing ───────────────────────────────────────────────────────
#
# Annotation ways (negative integer IDs) are spliced into the OSM graph by
# projecting their endpoints onto the nearest foreign edge and inserting a
# synthetic junction node (IDs -2000000 and below) at the projection point.


def _junction_neighbor_positions(planner):
    """
    Map each synthetic junction position to the set of its neighbor positions.

    Returns {(jx, jy): {(nx, ny), ...}} for every junction node the planner
    created while splicing annotations, with coordinates rounded for stable
    set comparison.
    """
    result = {}
    for node_id in planner.graph:
        if not (isinstance(node_id, int) and node_id <= -2000000):
            continue
        pos = tuple(np.round(planner.nodes[node_id].ravel()[:2], 6))
        neighbors = {
            tuple(np.round(planner.nodes[n].ravel()[:2], 6)) for n, _ in planner.graph[node_id]
        }
        result[pos] = neighbors
    return result


def _make_annotation_scenario():
    """
    A four-node straight footway plus an annotation way whose two endpoints
    project onto two different segments (0 and 2) of the footway.
    """
    nodes_coords = {
        10: (0.0, 0.0),
        11: (10.0, 0.0),
        12: (20.0, 0.0),
        13: (30.0, 0.0),
        20: (5.0, 3.0),
        21: (25.0, 3.0),
    }
    main_way = _make_footway(1, [10, 11, 12, 13], nodes_coords)
    annotation = _make_footway(-1, [20, 21], nodes_coords)
    return MockMapData([main_way, annotation], nodes_coords), main_way, annotation


def test_graph_planner_annotation_splits_two_segments_of_same_way():
    """
    Two splits on different segments of one way land between the correct nodes.

    The annotation endpoint at (5, 3) projects onto segment 0 and the one at
    (25, 3) onto segment 2. Each junction must be connected to the endpoints
    of its own segment; applying the segment-0 insert first must not shift the
    segment-2 junction between the wrong nodes.
    """
    md, _, _ = _make_annotation_scenario()
    planner = GraphPlanner(md)

    junctions = _junction_neighbor_positions(planner)

    assert set(junctions) == {(5.0, 0.0), (25.0, 0.0)}
    # Junction at (5, 0) sits inside segment 0 and connects to its annotation endpoint
    assert junctions[(5.0, 0.0)] == {(0.0, 0.0), (10.0, 0.0), (5.0, 3.0)}
    # Junction at (25, 0) sits inside segment 2 and connects to its annotation endpoint
    assert junctions[(25.0, 0.0)] == {(20.0, 0.0), (30.0, 0.0), (25.0, 3.0)}


def test_graph_planner_reconstruction_on_same_map_data():
    """
    Building a second planner on the same MapData works and gives identical results.

    Splicing must not leak synthetic node IDs into the shared Way objects:
    ``get_points()`` is rebuilt fresh on every construction, so a leaked ID
    would raise KeyError the second time around.
    """
    md, _, _ = _make_annotation_scenario()
    waypoints = np.array([[5.0, 3.0], [25.0, 3.0]])

    planner_a = GraphPlanner(md)
    planner_b = GraphPlanner(md)

    result_a = planner_a.plan(waypoints)
    result_b = planner_b.plan(waypoints)

    assert result_a is not None
    assert result_b is not None
    assert np.allclose(result_a, result_b)


def test_graph_planner_does_not_mutate_map_data_ways():
    """
    Planner construction leaves the shared Way.nodes lists untouched.
    """
    md, main_way, annotation = _make_annotation_scenario()

    GraphPlanner(md)

    assert main_way.nodes == [10, 11, 12, 13]
    assert annotation.nodes == [20, 21]


# ── plan() edge cases ────────────────────────────────────────────────────────


def _simple_planner(**kwargs):
    nodes_coords = {100: (0.0, 0.0), 101: (10.0, 0.0)}
    way = _make_footway(1, [100, 101], nodes_coords)
    md = MockMapData([way], nodes_coords)
    return GraphPlanner(md, **kwargs)


def test_graph_planner_fewer_than_two_waypoints_returns_none(caplog):
    """
    plan() honours its documented failure contract: None, not np.array([]).
    """
    planner = _simple_planner()

    with caplog.at_level("WARNING"):
        assert planner.plan(np.array([[5.0, 0.0]])) is None
        assert planner.plan(np.empty((0, 2))) is None

    assert any("two waypoints" in rec.message for rec in caplog.records)


def test_graph_planner_waypoint_beyond_snap_distance_returns_none(caplog):
    """
    A waypoint far from every edge fails the plan instead of snapping to the
    globally nearest edge hundreds of metres away.
    """
    planner = _simple_planner()  # default max_snap_distance = 100 m

    with caplog.at_level("WARNING"):
        result = planner.plan(np.array([[0.0, 0.0], [500.0, 0.0]]))

    assert result is None
    assert any("snap limit" in rec.message for rec in caplog.records)


def test_graph_planner_custom_snap_distance_allows_far_waypoint():
    planner = _simple_planner(max_snap_distance=1000.0)

    result = planner.plan(np.array([[0.0, 0.0], [500.0, 0.0]]))

    assert result is not None
    assert len(result) >= 2
    # The route stays on the network: the far (unsnappable-by-default) waypoint
    # is represented by its projection, the network end at x=10, not repeated
    # verbatim 490 m off the path.
    assert np.allclose(result[0], [0.0, 0.0])
    assert np.allclose(result[-1], [10.0, 0.0])


def test_graph_planner_waypoint_within_snap_distance_still_plans():
    planner = _simple_planner()

    # 50 m off the network is within the default 100 m snap limit
    result = planner.plan(np.array([[0.0, 50.0], [10.0, 0.0]]))

    assert result is not None
    assert len(result) >= 2


def test_graph_planner_l_shaped():
    """
    L-shaped footway: path must navigate around the corner.
    """
    nodes_coords = {100: (0.0, 0.0), 101: (10.0, 0.0), 102: (10.0, 10.0)}
    way = _make_footway(1, [100, 101, 102], nodes_coords)
    md = MockMapData([way], nodes_coords)
    planner = GraphPlanner(md)

    result = planner.plan(np.array([[0.0, 0.0], [10.0, 10.0]]))

    assert not isinstance(result, bool), "Expected a path, not False"
    assert len(result) >= 2
    xs = [p[0] for p in result]
    ys = [p[1] for p in result]
    # Must reach the far corner
    assert max(xs) == pytest.approx(10.0, abs=1.5)
    assert max(ys) == pytest.approx(10.0, abs=1.5)


def test_graph_planner_via_waypoint_makes_no_spur():
    """
    A via waypoint clicked beside the path is passed once, on the network,
    with no "projection, click, projection" spur of stacked points.
    """
    nodes_coords = {100 + i: (10.0 * i, 0.0) for i in range(6)}
    way = _make_footway(1, list(nodes_coords), nodes_coords)
    md = MockMapData([way], nodes_coords)
    planner = GraphPlanner(md)

    result = planner.plan(np.array([[0.0, 0.0], [20.4, 0.3], [50.0, 0.0]]))

    assert result is not None
    # Every vertex lies on the way, and the projection of the via point appears once
    assert np.allclose(result[:, 1], 0.0)
    assert sum(1 for p in result if p[0] == pytest.approx(20.4)) == 1
    _assert_no_stacked_points(result)


def test_graph_planner_via_waypoint_at_junction_makes_no_spur():
    """
    A via waypoint snapping just onto a side branch does not make the route step
    off the junction onto the branch and straight back.
    """
    nodes_coords = {
        100: (0.0, 0.0),
        101: (10.0, 0.0),
        102: (20.0, 0.0),
        103: (30.0, 0.0),
        104: (40.0, 0.0),
        200: (20.0, 10.0),
    }
    md = MockMapData(
        [
            _make_footway(1, [100, 101, 102, 103, 104], nodes_coords),
            _make_footway(2, [102, 200], nodes_coords),
        ],
        nodes_coords,
    )
    planner = GraphPlanner(md)

    result = planner.plan(np.array([[0.0, 0.0], [20.1, 0.3], [40.0, 0.0]]))

    assert result is not None
    _assert_no_stacked_points(result)


def test_graph_planner_keeps_genuine_dead_end_detour():
    """
    Spur collapsing must not swallow a real out-and-back: a waypoint on a long
    dead-end branch has to be visited and left the same way.
    """
    nodes_coords = {
        100: (0.0, 0.0),
        101: (20.0, 0.0),
        102: (40.0, 0.0),
        200: (20.0, 30.0),
    }
    md = MockMapData(
        [
            _make_footway(1, [100, 101, 102], nodes_coords),
            _make_footway(2, [101, 200], nodes_coords),
        ],
        nodes_coords,
    )
    planner = GraphPlanner(md)

    result = planner.plan(np.array([[0.0, 0.0], [20.0, 30.0], [40.0, 0.0]]))

    assert result is not None
    # The dead end is reached and the route comes back through the junction
    assert max(p[1] for p in result) == pytest.approx(30.0)
    assert sum(1 for p in result if np.allclose(p, [20.0, 0.0])) == 2


def _assert_no_stacked_points(path, tol=0.05):
    """
    No vertex coincides with its predecessor, and no vertex returns to where it
    was two steps ago — the two shapes a degenerate spur takes. Short forward
    steps are fine; a projection legitimately lands centimetres past a node.
    """
    duplicates = [i for i in range(1, len(path)) if np.linalg.norm(path[i] - path[i - 1]) <= tol]
    assert not duplicates, f"duplicate vertices at {duplicates}: {path}"
    spurs = [i for i in range(2, len(path)) if np.linalg.norm(path[i] - path[i - 2]) <= tol]
    assert not spurs, f"out-and-back spur ending at {spurs}: {path}"


def test_graph_planner_keep_start_keeps_the_raw_first_waypoint():
    """
    ``keep_start`` (planning from the robot's own pose) begins the route at the
    requested point itself, followed by its projection onto the network.
    """
    planner = _simple_planner()  # straight footway (0,0) -> (10,0)

    result = planner.plan(np.array([[2.0, 4.0], [10.0, 0.0]]), keep_start=True)

    assert result is not None
    assert np.allclose(result[0], [2.0, 4.0])
    assert np.allclose(result[1], [2.0, 0.0])
    # Only the first waypoint is kept verbatim; the goal is still its projection
    assert np.allclose(result[-1], [10.0, 0.0])


def test_graph_planner_keep_start_does_not_duplicate_on_network_start():
    """
    A robot already standing on the path must not produce two stacked points.
    """
    planner = _simple_planner()

    result = planner.plan(np.array([[2.0, 0.0], [10.0, 0.0]]), keep_start=True)

    assert result is not None
    assert np.allclose(result[0], [2.0, 0.0])
    _assert_no_stacked_points(result)


def test_graph_planner_keep_start_leaves_via_points_snapped():
    """
    ``keep_start`` must not resurrect the via-point spurs: only waypoint 0 is
    kept verbatim.
    """
    nodes_coords = {100 + i: (10.0 * i, 0.0) for i in range(6)}
    md = MockMapData([_make_footway(1, list(nodes_coords), nodes_coords)], nodes_coords)
    planner = GraphPlanner(md)

    result = planner.plan(np.array([[0.0, 5.0], [20.4, 0.3], [50.0, 0.0]]), keep_start=True)

    assert result is not None
    assert np.allclose(result[0], [0.0, 5.0])
    # The via point is not repeated off the network
    assert not any(p[1] == pytest.approx(0.3) for p in result)
    _assert_no_stacked_points(result)


def test_graph_planner_excludes_stairs_by_default():
    """
    ``highway=steps`` is a footway in OSM but a wheeled robot cannot take it:
    the default route detours instead of using the 10 m stairway shortcut.
    """
    planner = GraphPlanner(_stairs_shortcut_map())

    result = planner.plan(np.array([[0.0, 0.0], [0.0, 10.0]]))

    assert result is not None
    assert any(np.allclose(p, [-30.0, 5.0]) for p in result), "expected the footway detour"
    assert not any(p[0] == pytest.approx(20.0) for p in result), "the stairs were used"


def test_graph_planner_uses_stairs_when_nothing_is_excluded():
    """Both switches off (the default rule file refuses stairs as well)."""
    planner = GraphPlanner(
        _stairs_shortcut_map(), exclude_highway=(), traversability=TraversabilityRules()
    )

    result = planner.plan(np.array([[0.0, 0.0], [0.0, 10.0]]))

    assert result is not None
    assert any(np.allclose(p, [20.0, 0.0]) for p in result)
    assert any(np.allclose(p, [20.0, 10.0]) for p in result)
    assert not any(p[0] == pytest.approx(-30.0) for p in result)


def test_graph_planner_excluded_stairs_can_make_a_goal_unreachable():
    """The stairway is the only link: with it excluded there is no route."""
    nodes_coords = {100: (0.0, 0.0), 101: (20.0, 0.0), 201: (20.0, 10.0), 202: (0.0, 10.0)}
    md = MockMapData(
        [
            _make_footway(1, [100, 101], nodes_coords),
            _make_footway(2, [101, 201], nodes_coords, highway="steps"),
            _make_footway(3, [201, 202], nodes_coords),
        ],
        nodes_coords,
    )

    waypoints = np.array([[0.0, 0.0], [0.0, 10.0]])
    assert GraphPlanner(md).plan(waypoints) is None
    assert (
        GraphPlanner(md, exclude_highway=(), traversability=TraversabilityRules()).plan(waypoints)
        is not None
    )


def test_graph_planner_keep_goal_ends_at_the_requested_point():
    """
    ``keep_goal``: a goal 20 m off the footway is reached, the projection being
    the vertex before it (the final leg leaves the network).
    """
    planner = _simple_planner()  # straight footway (0,0) -> (10,0)

    result = planner.plan(np.array([[0.0, 0.0], [8.0, 20.0]]), keep_goal=True)

    assert result is not None
    assert np.allclose(result[-1], [8.0, 20.0])
    assert np.allclose(result[-2], [8.0, 0.0])
    _assert_no_stacked_points(result)


def test_graph_planner_without_keep_goal_ends_at_the_projection():
    planner = _simple_planner()

    result = planner.plan(np.array([[0.0, 0.0], [8.0, 20.0]]))

    assert result is not None
    assert np.allclose(result[-1], [8.0, 0.0])


def test_graph_planner_keep_goal_does_not_stack_an_on_network_goal():
    """A goal already on the path is not appended a second time."""
    planner = _simple_planner()

    result = planner.plan(np.array([[0.0, 0.0], [8.0, 0.3]]), keep_goal=True)

    assert result is not None
    assert np.allclose(result[-1], [8.0, 0.0])
    _assert_no_stacked_points(result)


# ── way costs ──────────────────────────────────────────────────────────────


def _surface_choice_map():
    """
    Two ways from (0, 0) to (100, 0): a straight 100 m gravel one and a
    123 m paved detour over (50, 36), so the planner takes the detour only once
    gravel costs more than 0.23 per metre.
    """
    nodes_coords = {
        100: (0.0, 0.0),
        101: (100.0, 0.0),
        200: (50.0, 36.0),  # 2 * hypot(50, 36) = 123.2 m
    }
    gravel = _make_footway(1, [100, 101], nodes_coords)
    gravel.tags = {"highway": "footway", "surface": "gravel"}
    paved = _make_footway(2, [100, 200, 101], nodes_coords)
    paved.tags = {"highway": "footway", "surface": "asphalt"}
    return MockMapData([gravel, paved], nodes_coords)


#: Tables that price only the surface, so the test does not depend on planner_defaults.yaml.
_COST_TABLES = {"highway_costs": {"footway": 0.0}, "surface_costs": {"gravel": 0.5}}
_FREE_TABLES = {"highway_costs": {"footway": 0.0}, "surface_costs": {}}


def _takes_the_detour(result):
    return any(np.allclose(p, [50.0, 36.0]) for p in result)


def test_graph_planner_prefers_the_paved_detour_when_the_surface_costs():
    planner = GraphPlanner(_surface_choice_map(), **_COST_TABLES)

    result = planner.plan(np.array([[0.0, 0.0], [100.0, 0.0]]))

    assert result is not None
    assert _takes_the_detour(result), "150 m of weighted gravel beats 123 m of asphalt"


def test_graph_planner_takes_the_short_way_when_nothing_costs():
    planner = GraphPlanner(_surface_choice_map(), **_FREE_TABLES)

    result = planner.plan(np.array([[0.0, 0.0], [100.0, 0.0]]))

    assert result is not None
    assert not _takes_the_detour(result), "with equal costs the shorter way wins"


def test_graph_planner_edge_factor_adds_the_table_and_the_rule_cost():
    rules = TraversabilityRules.from_dict(
        {"rules": [{"match": {"informal": "yes"}, "cost": 1.0}]}, source="test"
    )
    planner = GraphPlanner(_surface_choice_map(), traversability=rules, **_COST_TABLES)
    gravel, paved = planner.map_data.footways_list

    assert planner.edge_factor(gravel) == pytest.approx(1.5)
    assert planner.edge_factor(paved) == pytest.approx(1.0)
    informal = Way(id=9, nodes=[], tags={"highway": "footway", "informal": "yes"})
    assert planner.edge_factor(informal) == pytest.approx(2.0)


def test_graph_planner_reported_length_stays_geometric():
    """The weights bend the route; the length that comes back is the real one."""
    from map_data.pathsolver.route import path_length

    planner = GraphPlanner(_surface_choice_map(), **_COST_TABLES)

    result = planner.plan(np.array([[0.0, 0.0], [100.0, 0.0]]))

    assert path_length(result) == pytest.approx(2 * np.hypot(50.0, 36.0), abs=0.5)


def test_graph_planner_drops_ways_the_rules_refuse():
    rules = TraversabilityRules.from_dict(
        {"rules": [{"match": {"surface": "gravel"}, "traversable": False, "reason": "loose"}]},
        source="test",
    )
    planner = GraphPlanner(_surface_choice_map(), traversability=rules, **_FREE_TABLES)

    result = planner.plan(np.array([[0.0, 0.0], [100.0, 0.0]]))

    assert [w.id for w in planner._allowed_ways] == [2]
    assert result is not None
    assert _takes_the_detour(result)


# ── walkable areas ────────────────────────────────────────────────────────────
#
# A closed area=yes way is crossed along the shortest path inside its polygon
# (holes respected) between its entries, instead of walked around its rim.


def _route_length(route):
    return float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())


def _area_map(ring, feeders, holes=()):
    """
    A walkable area on *ring* (coordinates, first != last) plus footways
    *feeders* given as coordinate lists; coordinates equal to a ring vertex
    share its node.
    """
    coords = {}

    def node(xy):
        for nid, c in coords.items():
            if c == xy:
                return nid
        coords[len(coords) + 1] = xy
        return len(coords)

    ring_ids = [node(xy) for xy in ring]
    area = Way(
        id=1,
        nodes=[*ring_ids, ring_ids[0]],
        tags={"highway": "pedestrian", "area": "yes"},
        line=Polygon(ring, list(holes)),
    )
    ways = [area] + [
        _make_footway(10 + k, [node(xy) for xy in f], coords) for k, f in enumerate(feeders)
    ]
    return MockMapData(ways, coords)


_SQUARE = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]


def test_area_is_crossed_without_graph_edges():
    """
    Entries on opposite corners of a square: the route cuts the diagonal, and
    the graph gains no edge across the square.
    """
    md = _area_map(_SQUARE, [[(-10.0, 0.0), (0.0, 0.0)], [(20.0, 20.0), (30.0, 20.0)]])
    planner = GraphPlanner(md)

    route = planner.plan(np.array([[-10.0, 0.0], [30.0, 20.0]]))

    assert _route_length(route) == pytest.approx(20.0 + 800**0.5)
    assert all(v != 3 for v, _ in planner.graph[1])  # no corner-to-corner edge


def test_concave_area_crossing_stays_inside():
    """
    U-shaped area with entries on the tips of its arms: the route bends round
    the notch's corners instead of cutting across it or following the rim.
    """
    ring = [
        (0.0, 0.0),
        (30.0, 0.0),
        (30.0, 30.0),
        (20.0, 30.0),
        (20.0, 10.0),
        (10.0, 10.0),
        (10.0, 30.0),
        (0.0, 30.0),
    ]
    md = _area_map(ring, [[(0.0, 40.0), (0.0, 30.0)], [(30.0, 30.0), (30.0, 40.0)]])

    route = GraphPlanner(md).plan(np.array([[0.0, 40.0], [30.0, 40.0]]))

    assert _route_length(route) == pytest.approx(20.0 + 2 * 500**0.5 + 10.0)
    assert LineString(route[1:-1]).within(Polygon(ring).buffer(0.01))


def test_area_crossing_avoids_holes():
    """
    A hole in the middle of the square blocks the straight crossing; the route
    goes round the hole's corners.
    """
    ring = [(0.0, 0.0), (30.0, 0.0), (30.0, 15.0), (30.0, 30.0), (0.0, 30.0), (0.0, 15.0)]
    hole = [(10.0, 10.0), (20.0, 10.0), (20.0, 20.0), (10.0, 20.0)]
    md = _area_map(ring, [[(-10.0, 15.0), (0.0, 15.0)], [(30.0, 15.0), (40.0, 15.0)]], holes=[hole])

    route = GraphPlanner(md).plan(np.array([[-10.0, 15.0], [40.0, 15.0]]))

    assert _route_length(route) == pytest.approx(20.0 + 2 * 125**0.5 + 10.0)
    assert LineString(route).intersection(Polygon(hole).buffer(-0.01)).length == 0


def test_waypoints_inside_area_stay_put():
    """
    Waypoints inside an area are not snapped to its rim: one inside is reached
    straight from an entry, two inside are joined directly.
    """
    md = _area_map(_SQUARE, [[(-10.0, 0.0), (0.0, 0.0)], [(20.0, 20.0), (30.0, 20.0)]])
    planner = GraphPlanner(md)

    route = planner.plan(np.array([[-10.0, 0.0], [10.0, 10.0]]))
    assert route[-1] == pytest.approx([10.0, 10.0])
    assert _route_length(route) == pytest.approx(10.0 + 200**0.5)
    assert planner.snap_distance(np.array([10.0, 10.0])) == 0.0

    inside = planner.plan(np.array([[5.0, 5.0], [15.0, 15.0]]))
    assert inside == pytest.approx(np.array([[5.0, 5.0], [15.0, 15.0]]))


@pytest.mark.parametrize(("gap", "reachable"), [(0.8, True), (1.5, False)])
def test_area_entry_tolerance(gap, reachable):
    """
    A footway ending just short of the area (no shared node) still enters it
    within 1 m; farther away the two stay disconnected.
    """
    md = _area_map(_SQUARE, [[(-10.0, 10.0), (-gap, 10.0)], [(20.0, 20.0), (30.0, 20.0)]])

    route = GraphPlanner(md).plan(np.array([[-10.0, 10.0], [30.0, 20.0]]))

    assert (route is not None) == reachable


def test_waypoint_snapped_onto_area_rim_crosses_it():
    """
    A waypoint outside the square snaps onto its rim between two plain outline
    nodes, neither an entry: the route still crosses from there instead of
    walking the rim to the far corner.
    """
    md = _area_map(_SQUARE, [[(20.0, 20.0), (30.0, 20.0)]])

    route = GraphPlanner(md).plan(np.array([[10.0, -5.0], [30.0, 20.0]]))

    assert route[0] == pytest.approx([10.0, 0.0])
    assert _route_length(route) == pytest.approx(500**0.5 + 10.0)


def test_adjacent_areas_enter_each_other_on_shared_outline():
    """
    Two squares sharing an edge: its nodes lie on no way but the two outlines
    (and the shared edge is part of both), yet they are entries, so the route
    crosses from one square into the other instead of walking both rims.
    """
    coords = {
        1: (0.0, 0.0),
        2: (20.0, 0.0),
        3: (20.0, 20.0),
        4: (0.0, 20.0),
        5: (40.0, 0.0),
        6: (40.0, 20.0),
        7: (-10.0, 0.0),
        8: (50.0, 20.0),
    }

    def area(way_id, ring):
        return Way(
            id=way_id,
            nodes=[*ring, ring[0]],
            tags={"highway": "pedestrian", "area": "yes"},
            line=Polygon([coords[n] for n in ring]),
        )

    ways = [
        area(1, [1, 2, 3, 4]),
        area(2, [2, 5, 6, 3]),
        _make_footway(10, [7, 1], coords),
        _make_footway(11, [6, 8], coords),
    ]

    route = GraphPlanner(MockMapData(ways, coords)).plan(np.array([[-10.0, 0.0], [50.0, 20.0]]))

    # Through the shared corner (20, 0): the areas meet only at their nodes.
    assert _route_length(route) == pytest.approx(10.0 + 20.0 + 800**0.5 + 10.0)


# ── snapping past isolated fragments ─────────────────────────────────────────


def _stub_map(extra_ways=(), extra_coords=None):
    """
    Footway (0,0)-(100,0)-(100,100) plus an unconnected 4 m stub at y=3 above
    (48..52, 0), nearer to (50, 2.5) than the main footway is.
    """
    coords = {1: (0.0, 0.0), 2: (100.0, 0.0), 3: (100.0, 100.0), 8: (48.0, 3.0), 9: (52.0, 3.0)}
    coords.update(extra_coords or {})
    ways = [_make_footway(1, [1, 2, 3], coords), _make_footway(2, [8, 9], coords), *extra_ways]
    return MockMapData(ways, coords)


@pytest.mark.parametrize("reverse", [False, True])
def test_waypoint_nearest_an_isolated_stub_snaps_to_the_network(reverse):
    """The stub cannot reach the other end, so the waypoint snaps 2.5 m to the main way."""
    waypoints = np.array([[50.0, 2.5], [100.0, 50.0]])
    if reverse:
        waypoints = waypoints[::-1]

    route = GraphPlanner(_stub_map()).plan(waypoints)

    assert route is not None
    end = route[-1] if reverse else route[0]
    assert end == pytest.approx([50.0, 0.0])
    assert all(p[1] != pytest.approx(3.0) for p in route)


def test_snap_distances_measure_the_snap_plan_makes():
    """(50, 7) is 4 m from the stub but plans from the main way, 7 m away."""
    planner = GraphPlanner(_stub_map())
    waypoints = np.array([[50.0, 7.0], [100.0, 50.0]])

    route = planner.plan(waypoints)

    assert route[0] == pytest.approx([50.0, 0.0])
    assert planner.snap_distances(waypoints) == pytest.approx([7.0, 0.0])


def test_waypoint_inside_an_area_shares_its_component_with_the_network():
    """A start inside an area joined to the main way pulls the goal off the stub."""
    coords = {4: (100.0, -20.0), 5: (120.0, -20.0), 6: (120.0, 0.0)}
    square = Way(
        id=10,
        nodes=[2, 4, 5, 6, 2],
        tags={"highway": "pedestrian", "area": "yes"},
        line=Polygon([(100.0, 0.0), (100.0, -20.0), (120.0, -20.0), (120.0, 0.0)]),
    )

    route = GraphPlanner(_stub_map([square], coords)).plan(np.array([[110.0, -10.0], [50.0, 2.5]]))

    assert route is not None
    assert route[0] == pytest.approx([110.0, -10.0])
    assert route[-1] == pytest.approx([50.0, 0.0])
