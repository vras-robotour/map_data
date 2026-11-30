"""
route_planner's PlanRoute goal handling: cancels reach the grid planner by goal UUID.

The tests marked ``needs_ros`` use the real node module. The others run everywhere, on
a copy of the module imported against stubbed ROS packages (as test_osm_cloud does).
"""

import importlib
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import utm
from conftest import build_footway_network_mapdata
from shapely.geometry import LineString

import map_data
from map_data.annotations import load_mapdata_with_annotations
from map_data.map_data import MapData
from map_data.pathsolver import replan
from map_data.pathsolver.graph_planner import GraphPlanner
from map_data.pathsolver.route import RoutePlanningError
from map_data.utils.serialization import atomic_write_text
from map_data.utils.way import Way

try:
    route_planner = importlib.import_module("map_data.route_planner")
except ImportError:
    route_planner = None
needs_ros = pytest.mark.skipif(
    route_planner is None, reason="needs ROS 2 (rclpy, map_data_interfaces, ...)"
)

_ROS_STUBS = (
    "rclpy",
    "rclpy.action",
    "rclpy.callback_groups",
    "rclpy.executors",
    "rclpy.node",
    "rclpy.qos",
    "builtin_interfaces.msg",
    "geographic_msgs.msg",
    "geometry_msgs.msg",
    "nav_msgs.msg",
    "rcl_interfaces.msg",
    "ros2_numpy",
    "sensor_msgs.msg",
    "std_msgs.msg",
    "tf2_msgs.msg",
    "tf2_ros",
    "map_data_interfaces",
    "map_data_interfaces.action",
)


class _Shutdown(Exception):
    """Stand-in for rclpy.executors.ExternalShutdownException."""


class _FakeNode:
    """
    Just enough of rclpy.node.Node to construct a RoutePlanner.

    As in rclpy, a parameter declared after an on-set callback is registered goes
    through that callback, and a rejection fails the declaration.
    """

    overrides: dict = {}  # noqa: RUF012 - set per test, read by __init__

    def __init__(self, name):
        self.params: dict = {}
        self.subscriptions: dict = {}
        self.param_callbacks: list = []
        self._logger = MagicMock()

    def declare_parameter(self, name, default=None):
        value = self.overrides.get(name, default)
        for callback in self.param_callbacks:
            result = callback([SimpleNamespace(name=name, value=value)])
            if not result.successful:
                raise ValueError(result.reason)
        self.params[name] = value
        return SimpleNamespace(value=value)

    def get_parameter(self, name):
        return SimpleNamespace(value=self.params[name])

    def set_parameters(self, params):
        for param in params:
            for callback in self.param_callbacks:
                if not callback([param]).successful:
                    break
            else:
                self.params[param.name] = param.value

    def add_on_set_parameters_callback(self, callback):
        self.param_callbacks.append(callback)

    def create_publisher(self, *_args):
        return MagicMock()

    def create_subscription(self, msg_type, topic, callback, qos, **_kw):
        self.subscriptions[topic] = qos
        return MagicMock()

    def create_timer(self, *_args):
        return MagicMock()

    def get_logger(self):
        return self._logger


def _import_with_ros_stubs():
    """
    map_data.route_planner imported against stubs; sys.modules and the package's
    ``route_planner`` attribute are left as they were.
    """
    saved = {name: sys.modules.get(name) for name in (*_ROS_STUBS, "map_data.route_planner")}
    saved_attr = vars(map_data).get("route_planner")
    stubs = {name: MagicMock() for name in _ROS_STUBS}
    stubs["rclpy.node"].Node = _FakeNode
    stubs["rclpy"].Parameter = lambda name, value=None: SimpleNamespace(name=name, value=value)
    stubs["rclpy"].executors.ExternalShutdownException = _Shutdown
    stubs["rclpy.qos"].QoSProfile = lambda **kw: SimpleNamespace(**kw)
    stubs["rcl_interfaces.msg"].SetParametersResult = lambda successful, reason="": SimpleNamespace(
        successful=successful, reason=reason
    )
    stubs["sensor_msgs.msg"].NavSatStatus = SimpleNamespace(STATUS_NO_FIX=-1, STATUS_FIX=0)
    sys.modules.update(stubs)
    sys.modules.pop("map_data.route_planner", None)
    try:
        return importlib.import_module("map_data.route_planner")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        vars(map_data).pop("route_planner", None)
        if saved_attr is not None:
            map_data.route_planner = saved_attr


stubbed = _import_with_ros_stubs()


def test_the_stubbed_import_leaves_the_package_attribute_alone():
    """``from map_data import route_planner`` reads the attribute before sys.modules."""
    try:
        from map_data import route_planner as attr
    except ImportError:
        attr = None
    assert attr is route_planner


@pytest.fixture
def make_node(tmp_path):
    """A RoutePlanner on the fake Node, with *overrides* as its startup parameters."""

    def make(**overrides):
        _FakeNode.overrides = {"preload": False, "mission_dir": str(tmp_path)} | overrides
        return stubbed.RoutePlanner()

    yield make
    _FakeNode.overrides = {}


def _latlon(lat0, lon0, dx, dy):
    e0, n0, zn, zl = utm.from_latlon(lat0, lon0)
    return utm.to_latlon(e0 + dx, n0 + dy, zn, zl)


class _Handle:
    def __init__(self):
        self.goal_id = SimpleNamespace(uuid=list(uuid.uuid4().bytes))
        self.request = object()
        self.is_cancel_requested = False
        self.state = None

    def publish_feedback(self, _fb):
        pass

    def canceled(self):
        self.state = "canceled"

    def succeed(self):
        self.state = "succeeded"

    def abort(self):
        self.state = "aborted"


@needs_ros
def test_cancel_reaches_the_grid_planner_by_goal_uuid():
    handle = _Handle()
    tid = route_planner._transfer_id(handle)
    try:
        route_planner.RoutePlanner._cancel_cb(None, handle)
        assert replan._is_cancelled(tid)
    finally:
        replan._discard_cancelled(tid)


@needs_ros
@pytest.mark.parametrize(
    ("reason", "success", "cancel_requested", "state"),
    [
        ("cancelled", False, True, "canceled"),
        ("", True, False, "succeeded"),
        ("no_path", False, False, "aborted"),
    ],
)
def test_execute_ends_the_goal_by_its_result(reason, success, cancel_requested, state):
    handle = _Handle()
    handle.is_cancel_requested = cancel_requested
    seen = {}

    def plan(goal, feedback, transfer_id=None, cancel_requested=None):
        seen["transfer_id"] = transfer_id
        return SimpleNamespace(reason=reason, success=success)

    node = SimpleNamespace(_plan=plan, _log_result=lambda _r: None)
    route_planner.RoutePlanner._execute(node, handle)
    assert handle.state == state
    assert seen["transfer_id"] == route_planner._transfer_id(handle)


def _plan_node(md=None, path=None):
    return SimpleNamespace(
        _lock=threading.Lock(),
        local_frame="map",
        _publish_status=lambda _text: None,
        _resolve_mapdata=lambda _name: path,
        _load_map=lambda _path: md,
        _planner_defaults=lambda: {
            "algorithm": "graph",
            "highway_types": ["footway"],
            "spacing": 3.0,
            "max_snap_distance": 100.0,
            "cell_size": 0.25,
            "inflate_obstacles": 0.25,
            "simplify_path": True,
            "smooth_path": True,
        },
        _graph_planner=lambda _p, md, types, snap: GraphPlanner(
            md, highway_types=types, max_snap_distance=snap
        ),
        outside_map_tolerance=100.0,
        default_goal_max_snap=30.0,
        exclude_highway=sorted(stubbed.NON_ROUTABLE_HIGHWAY_VALUES),
        traversability_file="",
    )


def _goal(*points):
    from geographic_msgs.msg import GeoPoint  # ROS-only

    goal = route_planner.PlanRoute.Goal()
    goal.waypoints = [GeoPoint(latitude=lat, longitude=lon) for lat, lon in points]
    return goal


@needs_ros
def test_plan_fails_busy_instead_of_waiting_for_the_running_plan():
    """A plan waiting for the lock holds an executor thread, starving cancels and fixes."""
    node = _plan_node()
    node._lock.acquire()
    result = route_planner.RoutePlanner._plan(node, _goal((50.0, 14.0), (50.0, 14.001)), None)
    assert (result.success, result.reason) == (False, "busy")
    assert node._lock.locked()  # still the running plan's


@needs_ros
def test_a_topic_goal_waits_for_the_running_plan(footway_network_mapdata):
    """~/goal has no retry, so it waits (e.g. for the startup preload) instead of failing."""
    path, lat0, lon0 = footway_network_mapdata
    md, _ = load_mapdata_with_annotations(path)
    node = _plan_node(md, path)
    node._lock.acquire()
    threading.Timer(0.2, node._lock.release).start()
    goal = _goal(_latlon(lat0, lon0, 0.0, 0.0), _latlon(lat0, lon0, 200.0, 50.0))
    result = route_planner.RoutePlanner._plan(node, goal, None, wait=True)
    assert result.reason == "snap_too_far"  # planned, past the lock
    assert not node._lock.locked()


@needs_ros
def test_plan_goal_too_far_from_any_footway_fails_with_snap_too_far(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md, _ = load_mapdata_with_annotations(path)
    start, goal = _latlon(lat0, lon0, 0.0, 0.0), _latlon(lat0, lon0, 200.0, 50.0)  # 50 m off
    node = _plan_node(md, path)
    result = route_planner.RoutePlanner._plan(node, _goal(start, goal), None)
    assert (result.success, result.reason) == (False, "snap_too_far")
    assert "goal limit 30 m" in result.message
    assert not node._lock.locked()


@needs_ros
def test_a_grid_goal_uses_the_nodes_rules(footway_network_mapdata, tmp_path, monkeypatch):
    """exclude_highway/traversability_file reach the grid planner, not just the graph one."""
    path, lat0, lon0 = footway_network_mapdata
    md = MapData.load(str(path))
    e0, n0, _, _ = utm.from_latlon(lat0, lon0)
    # A wall at y=50 that only the T-branch, retagged as stairs, crosses.
    wall = LineString([(e0 - 1000.0, n0 + 50.0), (e0 + 1000.0, n0 + 50.0)]).buffer(1.0)
    md.barriers_list.append(Way(id=9, is_area=True, nodes=[], tags={}, line=wall, in_out=""))
    next(w for w in md.footways_list if w.id == 2).tags["highway"] = "steps"
    rules = tmp_path / "allow_all.yaml"
    rules.write_text("rules: []\n")
    node = _plan_node(md, path)
    node.exclude_highway, node.traversability_file = [], str(rules)
    node.default_keep_goal = True

    real_plan_route = route_planner.plan_route

    def planned(*args, **kwargs):
        real_plan_route(*args, **kwargs)  # no_path if the stairs are refused
        raise RoutePlanningError("planned", "stop before publishing")

    monkeypatch.setattr(route_planner, "plan_route", planned)
    goal = _goal(_latlon(lat0, lon0, 100.0, 10.0), _latlon(lat0, lon0, 100.0, 90.0))
    goal.algorithm, goal.cell_size = "astar", 0.5
    result = route_planner.RoutePlanner._plan(node, goal, None)
    assert result.reason == "planned"


# ── stubbed-ROS tests: run without ROS ─────────────────────────────────────────


def test_node_constructs_against_the_stubs(make_node):
    node = make_node()
    assert node.params["algorithm"] == "graph"


def test_main_configures_python_logging(monkeypatch):
    """Library loggers (RRT fallback, traversability summary) are lost without a handler."""
    setup = MagicMock()
    executor = MagicMock()
    executor.return_value.spin.side_effect = KeyboardInterrupt
    monkeypatch.setattr(stubbed, "setup_logging", setup)
    monkeypatch.setattr(stubbed, "RoutePlanner", MagicMock())
    monkeypatch.setattr(stubbed, "MultiThreadedExecutor", executor)

    stubbed.main()

    setup.assert_called_once_with()


def test_goal_topic_is_volatile(make_node):
    """A latched reader misses volatile publishers and replays an old goal after a respawn."""
    node = make_node()
    qos = node.subscriptions["~/goal"]
    assert getattr(qos, "durability", None) != stubbed.QoSDurabilityPolicy.TRANSIENT_LOCAL


@pytest.mark.parametrize(("status", "kept"), [(-1, False), (0, True), (2, True)])
def test_a_fix_without_a_position_is_not_the_robots(status, kept):
    """A driver without a fix may publish placeholder coordinates with status -1."""
    node = SimpleNamespace(_fix=None, _fix_time=0.0)
    msg = SimpleNamespace(latitude=0.0, longitude=0.0, status=SimpleNamespace(status=status))
    stubbed.RoutePlanner._fix_cb(node, msg)
    assert (node._fix is msg) is kept


def test_the_goal_limit_checks_the_snap_the_planner_makes(footway_network_mapdata, monkeypatch):
    """A goal 28 m from an isolated stub but 31 m from the network is past the 30 m limit."""
    path, lat0, lon0 = footway_network_mapdata
    md, _ = load_mapdata_with_annotations(path)
    e0, n0, _, _ = utm.from_latlon(lat0, lon0)
    for nid, dx in ((301, 48.0), (302, 52.0)):
        lat, lon = _latlon(lat0, lon0, dx, 3.0)
        md.nodes_cache[nid] = {"lat": lat, "lon": lon, "tags": {}}
    stub = LineString([(e0 + 48.0, n0 + 3.0), (e0 + 52.0, n0 + 3.0)])
    md.footways_list.append(Way(id=4, nodes=[301, 302], tags={"highway": "footway"}, line=stub))

    def planned(*_args, **_kwargs):
        raise RoutePlanningError("planned", "passed the goal limit")

    monkeypatch.setattr(stubbed, "plan_route", planned)
    points = [_latlon(lat0, lon0, 150.0, 0.0), _latlon(lat0, lon0, 50.0, 31.0)]
    goal = SimpleNamespace(
        mapdata_file="",
        start_from_robot=False,
        waypoints=[SimpleNamespace(latitude=lat, longitude=lon) for lat, lon in points],
        algorithm="",
        highway_types=[],
        spacing=0.0,
        max_snap_distance=0.0,
        cell_size=0.0,
        inflate_obstacles=0.0,
        simplify_path=True,
        smooth_path=True,
    )
    node = _plan_node(md, path)
    node.default_keep_goal = True
    result = stubbed.RoutePlanner._plan(node, goal, None)
    assert (result.success, result.reason) == (False, "snap_too_far")
    assert "the goal is 31.0 m" in result.message


def _stub_goal(*points, **fields):
    """A PlanRoute goal for the stubbed module, every planner field left to the defaults."""
    return SimpleNamespace(
        **{
            "mapdata_file": "",
            "start_from_robot": False,
            "waypoints": [SimpleNamespace(latitude=lat, longitude=lon) for lat, lon in points],
            "algorithm": "",
            "highway_types": [],
            "spacing": 0.0,
            "max_snap_distance": 0.0,
            "cell_size": 0.0,
            "inflate_obstacles": 0.0,
            "simplify_path": True,
            "smooth_path": True,
            "save_gpx": "-",
        }
        | fields
    )


def _plan(node, goal):
    result = stubbed.RoutePlanner._plan(node, goal, None)
    assert not node._lock.locked()
    return result.success, result.reason, result.message


def test_start_from_robot_without_a_fix_fails_with_no_fix(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md, _ = load_mapdata_with_annotations(path)
    node = _plan_node(md, path)
    node._current_fix, node.gps_fix_topic = lambda: None, "/fix"
    goal = _stub_goal(_latlon(lat0, lon0, 100.0, 0.0), start_from_robot=True)
    assert _plan(node, goal)[:2] == (False, "no_fix")


@pytest.mark.parametrize("name", ["../outside.mapdata", "missing.mapdata", ""])
def test_a_map_outside_data_dir_or_missing_fails_with_file_not_found(tmp_path, name):
    """A goal may not name a file outside data_dir, however it spells the path."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    build_footway_network_mapdata(tmp_path / "outside.mapdata")
    node = _plan_node()
    node.data_dir, node.mapdata_file = str(data_dir), ""
    node._resolve_mapdata = lambda n: stubbed.RoutePlanner._resolve_mapdata(node, n)
    ok, reason, message = _plan(node, _stub_goal((50.0, 14.0), (50.0, 14.001), mapdata_file=name))
    assert (ok, reason) == (False, "file_not_found")
    assert str(data_dir) in message


def test_an_unreadable_map_fails_with_file_not_found(tmp_path):
    path = tmp_path / "broken.mapdata"
    path.write_text("not a map")
    node = _plan_node(path=path)
    node._load_map = lambda p: MapData.load(str(p))
    ok, reason, message = _plan(node, _stub_goal((50.0, 14.0), (50.0, 14.001)))
    assert (ok, reason) == (False, "file_not_found")
    assert message.startswith(f"could not load {path}")


def test_a_goal_off_the_map_fails_with_goal_outside_map(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md, _ = load_mapdata_with_annotations(path)
    node = _plan_node(md, path)
    goal = _stub_goal(_latlon(lat0, lon0, 100.0, 0.0), _latlon(lat0, lon0, 5000.0, 0.0))
    ok, reason, message = _plan(node, goal)
    assert (ok, reason) == (False, "goal_outside_map")
    assert message.endswith(f": {path}")  # names the file: usually the wrong one is loaded


def test_a_bug_fails_the_goal_with_internal_error(footway_network_mapdata):
    path, lat0, lon0 = footway_network_mapdata
    md, _ = load_mapdata_with_annotations(path)
    node = _plan_node(md, path)
    node.get_logger = MagicMock()

    def broken(*_args):
        raise KeyError("boom")

    node._graph_planner = broken
    goal = _stub_goal(_latlon(lat0, lon0, 100.0, 0.0), _latlon(lat0, lon0, 100.0, 40.0))
    assert _plan(node, goal) == (False, "internal_error", "KeyError: 'boom'")
    node.get_logger().error.assert_called_once()  # with the traceback


def test_a_reloaded_map_drops_the_planners_of_the_old_one(footway_network_mapdata):
    """Planners hit only for the cached MapData object, so older ones only hold memory."""
    path, _, _ = footway_network_mapdata
    node = SimpleNamespace(
        annotations="none",
        traversability_file="",
        exclude_highway=["steps"],
        _map_cache=None,
        _planner_cache={"old": object()},
        get_logger=MagicMock,
    )
    first = stubbed.RoutePlanner._load_map(node, path)
    node._planner_cache["current"] = object()
    assert stubbed.RoutePlanner._load_map(node, path) is first  # a cache hit keeps them
    assert "current" in node._planner_cache

    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert stubbed.RoutePlanner._load_map(node, path) is not first
    assert node._planner_cache == {}


def _set(node, **values):
    params = [SimpleNamespace(name=name, value=value) for name, value in values.items()]
    results = [callback(params) for callback in node.param_callbacks]
    return all(r.successful for r in results), [r.reason for r in results if not r.successful]


def test_startup_parameters_reach_the_node(make_node):
    node = make_node(mapdata_file="kn.mapdata", algorithm="astar")
    assert node.mapdata_file == "kn.mapdata"
    assert node.params["algorithm"] == "astar"


def test_empty_lists_from_a_params_file_do_not_crash_the_node(make_node):
    """rcl turns a params file's ``[]`` into an unset parameter, whose value is None."""
    node = make_node(exclude_highway=None, highway_types=None)
    assert node.exclude_highway == []  # the documented "route over everything"
    assert node.params["highway_types"] == ["footway"]
    node.get_logger().warning.assert_called()


@pytest.mark.parametrize("name", ["mapdata_file", "fix_max_age", "goal_topic", "annotations"])
def test_a_parameter_read_only_at_startup_is_rejected(make_node, name):
    """Accepting it would show the new value in ``ros2 param get`` with no effect."""
    node = make_node()
    assert _set(node, **{name: "x"}) == (False, [f"{name} is read at startup; restart the node"])


def test_auto_named_routes_within_a_second_do_not_overwrite(tmp_path, monkeypatch):
    """Warm graph plans take a few ms; both routes are kept, each written atomically."""
    clock = iter([1000.1, 1000.2])
    fake_time = SimpleNamespace(
        time=lambda: next(clock), strftime=time.strftime, localtime=time.gmtime
    )
    monkeypatch.setattr(stubbed, "time", fake_time)
    spy = MagicMock(side_effect=atomic_write_text)
    monkeypatch.setattr(stubbed, "atomic_write_text", spy, raising=False)
    node = SimpleNamespace(mission_dir=str(tmp_path), get_logger=MagicMock)
    route = SimpleNamespace(latlon=[(50.0, 14.0), (50.001, 14.001)])

    first = stubbed.RoutePlanner._save_gpx(node, route, "")
    second = stubbed.RoutePlanner._save_gpx(node, route, "")

    assert first != second
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        Path(p).name for p in (first, second)
    )
    assert spy.call_count == 2


VALID_PLANNER_VALUES = {
    "algorithm": "rrt",
    "highway_types": ["footway", "road"],
    "spacing": -1.0,  # the planner's own vertices
    "max_snap_distance": 20.0,
    "cell_size": 0.5,
    "inflate_obstacles": 0.0,
    "simplify_path": False,
    "smooth_path": True,
    "use_sim_time": True,
}


@pytest.mark.parametrize("name", [*stubbed.PLANNER_PARAMETERS, "use_sim_time"])
def test_planner_parameters_stay_settable(make_node, name):
    """They are read on every goal (use_sim_time by rclpy's TimeSource)."""
    assert _set(make_node(), **{name: VALID_PLANNER_VALUES[name]}) == (True, [])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("algorithm", "bogus"),
        ("algorithm", ""),
        ("highway_types", ["bogus"]),
        ("highway_types", ["footway", "track"]),
        ("highway_types", []),
        ("highway_types", None),  # ros2 param set ... "[]"
        ("spacing", 0.05),
        ("spacing", float("inf")),
        ("spacing", float("nan")),
        ("max_snap_distance", 0.0),
        ("max_snap_distance", -1.0),
        ("max_snap_distance", float("nan")),
        ("cell_size", 0.0),
        ("cell_size", float("inf")),
        ("inflate_obstacles", -0.1),
        ("inflate_obstacles", float("nan")),
    ],
)
def test_an_unusable_planner_parameter_is_rejected(make_node, name, value):
    """Accepted, it would fail (or misroute) every later goal that falls back to it."""
    node = make_node()
    before = node.params[name]
    ok, reasons = _set(node, **{name: value})
    assert not ok
    assert reasons[0].startswith(name)
    assert node.params[name] == before
