"""TrackerNode in a real rclpy context: config, subscription types, live reconfiguration."""

import json
import threading
import time

import pytest

from map_data.viewer import ros_node
from map_data.viewer.tracker_config import HEADING_TYPES, SETTINGS, TrackerConfigError

pytestmark = pytest.mark.skipif(
    not ros_node.ROS_AVAILABLE, reason="needs ROS 2 (rclpy, nav2_msgs, ...)"
)

TOPICS = [s.name for s in SETTINGS if s.name.endswith("_topic")]


def topic_type(name, settings):
    """Message type TrackerNode subscribes to setting ``name`` with."""
    if name == "heading_topic":
        return HEADING_TYPES.get(settings.get("heading_type", ""), "")
    return next((s.msg_type for s in SETTINGS if s.name == name), "")


@pytest.fixture
def make_node():
    rclpy = ros_node.rclpy
    started = not rclpy.ok()
    if started:
        rclpy.init()
    nodes = []

    def make(config=None):
        nodes.append(ros_node.TrackerNode(config))
        return nodes[-1]

    yield make
    for node in nodes:
        node.destroy_node()
    if started:
        rclpy.shutdown()


def _subscribed(node):
    """Topic -> message type (``pkg/msg/Name``) of the tracker's own subscriptions."""
    out = {}
    for sub in node._tracker_subscriptions:
        pkg, kind = sub.msg_type.__module__.split(".")[:2]
        out[sub.topic_name] = f"{pkg}/{kind}/{sub.msg_type.__name__}"
    return out


def test_subscribes_with_the_types_the_web_app_shows(make_node):
    every_topic = {name: f"/t/{name}" for name in TOPICS}
    # heading_topic, battery_state_topic, temperature_topic and commander_state_topic replace
    # a fallback topic, so the fallbacks are only subscribed with those empty
    fallbacks = {
        "heading_topic": "",
        "battery_state_topic": "",
        "temperature_topic": "",
        "commander_state_topic": "",
    }
    seen = set()
    for config in ({**every_topic, "heading_type": "yaw_vector3"}, {**every_topic, **fallbacks}):
        node = make_node(config)
        for topic, msg_type in _subscribed(node).items():
            name = topic.removeprefix("/t/")
            assert msg_type == topic_type(name, node.settings()), name
            seen.add(name)
    assert seen == set(TOPICS)


def test_config_values_become_parameters(make_node):
    node = make_node({"gps_fix_topic": "/fix", "heading_type": "odometry", "trail_length": 7})
    assert node.get_parameter("gps_fix_topic").value == "/fix"
    assert node.settings()["heading_type"] == "odometry"
    assert node.trail.maxlen == 7
    assert "/fix" in _subscribed(node)


def test_apply_settings_resubscribes_and_restarts_telemetry(make_node):
    node = make_node({"path_topic": "/old_path", "goal_topic": ""})
    with node._lock:
        node.waypoints_gps = [{"lat": 50.0, "lon": 14.0}]
    node.get_telemetry()

    assert node.apply_settings({"path_topic": "", "goal_topic": "/goal"}) is True
    subscribed = _subscribed(node)
    assert "/old_path" not in subscribed
    assert subscribed["/goal"] == "geometry_msgs/msg/PoseStamped"
    assert node.get_parameter("goal_topic").value == "/goal"
    telemetry = node.get_telemetry()
    assert telemetry["enabled_features"]["path"] is False
    assert telemetry["enabled_features"]["goal"] is True
    assert telemetry["mission"]["waypoints"] == []

    assert node.apply_settings({"goal_topic": "/goal"}) is False


@pytest.mark.parametrize(
    "bad",
    [
        {"path_topic": "/1bad"},
        {"goal_topic": "/a//b"},
        {"heading_type": "gps"},
        {"trail_length": "3"},
    ],
)
def test_apply_settings_changes_nothing_when_invalid(make_node, bad):
    node = make_node({"path_topic": "/p"})
    before = _subscribed(node)
    with pytest.raises(TrackerConfigError):
        node.apply_settings({"joy_topic": "/joy", **bad})
    assert _subscribed(node) == before
    assert node.settings()["joy_topic"] == ""


def test_plan_clears_on_empty_path_and_when_the_planner_exits(make_node):
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path

    node = make_node({"path_topic": "/plan", "goal_topic": "/goal", "earth_frame": ""})
    pub = node.create_publisher(Path, "/plan", 10)
    goal_pub = node.create_publisher(PoseStamped, "/goal", 10)
    stale = ros_node.PLAN_STALE_TIMEOUT + 1
    with node._lock:
        node.waypoints_gps = [{"lat": 50.0, "lon": 14.0}]
        node.goal_gps = {"lat": 50.0, "lon": 14.0}
        node._last_plan_time = node._last_goal_time = time.time()
    # crl_commander sends empty plans at 20 Hz between goals: one does not clear the plan
    node._path_callback(Path())
    node._drop_orphaned_plan()
    assert node.waypoints_gps
    assert node.goal_gps
    # ... but empties persisting past PLAN_STALE_TIMEOUT do, and take a quiet goal with them
    with node._lock:
        node._last_plan_time -= stale
    node._drop_orphaned_plan()
    assert node.waypoints_gps == []
    assert node.goal_gps  # goal still republished
    with node._lock:
        node._last_goal_time -= stale
    node._drop_orphaned_plan()
    assert node.goal_gps is None

    # silence alone (nav2 publishes a plan once) never clears it
    with node._lock:
        node.waypoints_gps = [{"lat": 50.0, "lon": 14.0}]
        node._last_plan_time = node._last_empty_plan_time = 0.0
    node._drop_orphaned_plan()
    assert node.waypoints_gps  # still published
    node.destroy_publisher(pub)
    node.destroy_publisher(goal_pub)
    node._drop_orphaned_plan()
    assert node.waypoints_gps == []


def test_route_keeps_its_shape_and_long_ones_are_thinned(make_node):
    """A mission route is sparse already: drawing it must not cut its corners."""
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path

    node = make_node({"sequence_path_topic": "/route", "earth_frame": "", "utm_frame": "utm"})

    def route(n):
        msg = Path()
        msg.header.frame_id = "utm"  # no TF lookup needed
        for i in range(n):
            pose = PoseStamped()
            pose.pose.position.x, pose.pose.position.y = 500000.0 + i, 5551000.0 + i
            msg.poses.append(pose)
        return msg

    node._sequence_path_callback(route(98))  # a Stromovka-sized route: every waypoint kept
    assert len(node.sequence_gps) == 98
    node._sequence_path_callback(route(5000))
    assert 200 <= len(node.sequence_gps) <= 201  # thinned, last point kept


def test_latched_geometry_that_beats_its_tf_is_shown_once_the_tf_arrives(make_node):
    """A latched topic never redelivers, so a message converted before /tf_static is kept."""
    from geometry_msgs.msg import Pose, PoseArray, PoseStamped, TransformStamped
    from nav_msgs.msg import Path
    from tf2_msgs.msg import TFMessage

    node = make_node(
        {
            "sequence_path_topic": "/route",
            "intersections_topic": "/junctions",
            "active_intersection_topic": "/junction",
            "earth_frame": "FP_ECEF",
            "tf_static_only": True,
        }
    )

    def route(n):
        msg = Path()
        msg.header.frame_id = "FP_ENU0"
        msg.poses = [PoseStamped() for _ in range(n)]
        for i, pose in enumerate(msg.poses):
            pose.pose.position.y = float(i)
        return msg

    junctions = PoseArray()
    junctions.header.frame_id = "FP_ENU0"
    junctions.poses = [Pose(), Pose()]
    junction = PoseStamped()
    junction.header.frame_id = "FP_ENU0"

    node._sequence_path_callback(route(2))
    node._intersections_callback(junctions)
    node._active_intersection_callback(junction)
    node._retry_pending_latched()  # still no TF
    assert (node.sequence_gps, node.intersections_gps) == ([], [])
    assert node.active_intersection_gps is None

    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = "FP_ECEF", "FP_ENU0"
    t.transform.translation.x = 6378137.0  # FP_ENU0 axes parallel to ECEF at lat 0, lon 0
    t.transform.rotation.w = 1.0
    node._tf_static_callback(TFMessage(transforms=[t]))
    node._sequence_path_callback(route(3))  # a newer message replaces the pending one
    node._retry_pending_latched()

    assert len(node.sequence_gps) == 3
    assert node.intersections_gps == [{"lat": 0.0, "lon": 0.0}] * 2
    assert node.active_intersection_gps == {"lat": 0.0, "lon": 0.0}
    assert node._pending_latched == {}


def test_a_republished_plan_is_not_resent(make_node):
    """crl_commander republishes plan and goal at 20 Hz; an equal copy changes nothing."""
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path

    node = make_node({"path_topic": "/plan", "goal_topic": "/goal", "earth_frame": ""})

    def plan():
        msg = Path()
        msg.header.frame_id = "utm"  # no TF lookup needed
        msg.poses = [PoseStamped() for _ in range(3)]
        for i, pose in enumerate(msg.poses):
            pose.pose.position.x, pose.pose.position.y = 500000.0 + i, 5551000.0
        return msg

    goal = PoseStamped()
    goal.header.frame_id = "utm"
    goal.pose.position.x, goal.pose.position.y = 500002.0, 5551000.0
    node._path_callback(plan())
    node._goal_callback(goal)
    assert len(node.get_telemetry()["mission"]["waypoints"]) == 3
    planned_at = node._last_plan_time

    node._path_callback(plan())
    node._goal_callback(goal)
    assert node.get_telemetry() is None
    assert node._last_plan_time >= planned_at  # still counts as a live plan


def test_clear_trail_forgets_the_fixes_and_marks_the_telemetry_dirty(make_node):
    node = make_node({"gps_fix_topic": "/fix", "earth_frame": ""})
    with node._lock:
        node.trail.extend([{"lat": 50.0, "lon": 14.0}, {"lat": 50.1, "lon": 14.1}])
        node._dirty = False

    assert node.clear_trail() == 2
    assert list(node.trail) == []
    assert node._dirty  # the browser is told at once, not only on the next fix
    assert node.clear_trail() == 0


def _fix(lat, lon, status=0):
    from sensor_msgs.msg import NavSatFix

    msg = NavSatFix()
    msg.latitude, msg.longitude, msg.status.status = lat, lon, status
    return msg


def test_trail_comes_from_the_filtered_fix_when_its_topic_is_on(make_node):
    node = make_node({"gps_fix_topic": "/fix", "gps_filtered_topic": "/ekf", "trail_min_step": 0.0})
    node._gps_callback(_fix(50.0, 14.0))
    assert list(node.trail) == []  # a raw fix beside the filtered one would zigzag the trail
    node._ekf_callback(_fix(50.1, 14.1))
    assert list(node.trail) == [{"lat": 50.1, "lon": 14.1}]


def test_trail_comes_from_the_raw_fix_without_a_filtered_topic(make_node):
    node = make_node({"gps_fix_topic": "/fix", "gps_filtered_topic": ""})
    node._gps_callback(_fix(50.0, 14.0))
    assert list(node.trail) == [{"lat": 50.0, "lon": 14.0}]


@pytest.mark.parametrize("callback", ["_gps_callback", "_ekf_callback"])
@pytest.mark.parametrize(("lat", "lon", "status"), [(50.0, 14.0, -1), (float("nan"), 14.0, 0)])
def test_a_fix_without_a_position_is_dropped(make_node, callback, lat, lon, status):
    node = make_node({"gps_fix_topic": "/fix", "gps_filtered_topic": "/ekf"})
    getattr(node, callback)(_fix(lat, lon, status))
    assert node.pose_gps is None
    assert node.pose_ekf is None
    assert list(node.trail) == []
    json.dumps(node.get_telemetry(), allow_nan=False)  # a NaN would break the browser's parser


def test_apply_settings_while_the_executor_spins(make_node):
    """The viewer calls apply_settings from a Flask thread while the node is spinning."""
    from std_msgs.msg import Float32

    node = make_node({"battery_state_topic": "", "bus_voltage_topic": "/v0"})
    try:
        from rclpy.experimental.events_executor import EventsExecutor

        executor = EventsExecutor()
    except ImportError:
        executor = ros_node.rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    pubs = {t: node.create_publisher(Float32, t, 10) for t in ("/v0", "/v1")}
    try:
        for i in range(10):
            topic = f"/v{i % 2}"
            node.apply_settings({"bus_voltage_topic": topic})
            deadline = time.time() + 5
            while node.bus_voltage != float(i + 1) and time.time() < deadline:
                pubs[topic].publish(Float32(data=float(i + 1)))
                time.sleep(0.02)
            assert node.bus_voltage == float(i + 1), topic
    finally:
        executor.shutdown()
        spinner.join(5)
    assert not spinner.is_alive()


def test_planner_parameters_come_from_the_route_planner_node(make_node):
    """The viewer's planner toggles start from route_planner's parameters, read live."""
    import os

    ns = f"/test_{os.getpid()}"  # keeps a real /route_planner on the same domain out
    node = make_node({"planner_node": f"{ns}/route_planner"})
    names = ("cell_size", "inflate_obstacles", "simplify_path", "smooth_path")
    assert node.planner_parameters(names) is None  # not running: no wait

    planner = ros_node.Node("route_planner", namespace=ns)
    for name, value in zip(names, (0.5, 0.0, False, True), strict=True):
        planner.declare_parameter(name, value)
    try:
        from rclpy.experimental.events_executor import EventsExecutor

        executor = EventsExecutor()
    except ImportError:
        executor = ros_node.rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(planner)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        deadline = time.time() + 5
        while (params := node.planner_parameters(names)) is None and time.time() < deadline:
            time.sleep(0.05)
        assert params == dict(zip(names, (0.5, 0.0, False, True), strict=True))
        assert node.planner_parameters(("cell_size", "not_declared")) == {}
    finally:
        executor.shutdown()
        spinner.join(5)
        planner.destroy_node()
    assert not spinner.is_alive()


def test_action_feedback_messages_move_the_current_waypoint(make_node):
    """``<action>/_action/feedback`` carries FeedbackMessage: the goal id plus the feedback."""
    from nav2_msgs.action import FollowGPSWaypoints, FollowWaypoints, NavigateThroughPoses

    node = make_node()
    node.num_waypoints = 5
    msg = NavigateThroughPoses.Impl.FeedbackMessage()
    msg.feedback.number_of_poses_remaining = 2
    node._feedback_callback(msg)
    assert node.current_waypoint == 3

    for action in (FollowWaypoints, FollowGPSWaypoints):
        msg = action.Impl.FeedbackMessage()
        msg.feedback.current_waypoint = 4
        node._feedback_callback(msg)
        assert node.current_waypoint == 4


def test_collision_action_names_match_nav2():
    from nav2_msgs.msg import CollisionMonitorState as State

    for name in ("DO_NOTHING", "STOP", "SLOWDOWN", "APPROACH", "LIMIT"):
        assert ros_node._COLLISION_ACTIONS[getattr(State, name)] == name


def test_telemetry_sends_geometry_only_when_it_changes(make_node):
    node = make_node({"gps_fix_topic": "/fix", "gps_filtered_topic": "", "trail_min_step": 0.0})
    route = [{"lat": 50.0, "lon": 14.0}, {"lat": 50.1, "lon": 14.1}]
    node._set(sequence_gps=route)
    node._gps_callback(_fix(50.0, 14.0))

    first = node.get_telemetry()
    assert first["position"]["trail"] == [{"lat": 50.0, "lon": 14.0}]
    assert first["mission"]["sequence"] == route

    node._gps_callback(_fix(50.123456789, 14.0))
    second = node.get_telemetry()
    assert "trail" not in second["position"]
    assert second["position"]["trail_append"] == [{"lat": 50.1234568, "lon": 14.0}]
    assert second["position"]["trail_total"] == 2
    assert "sequence" not in second["mission"]

    full = node.snapshot()  # a connecting browser; the broadcast state stays as it was
    assert len(full["position"]["trail"]) == 2
    assert full["mission"]["sequence"] == route
    node._set(bus_voltage=24.0)
    assert set(node.get_telemetry()["mission"]) == {"current_waypoint_index"}

    node.clear_trail()
    assert node.get_telemetry()["position"]["trail"] == []
