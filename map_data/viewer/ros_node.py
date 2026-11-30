"""
ROS 2 side of the viewer's Tracker mode.

``TrackerNode`` subscribes to a configurable set of robot topics and turns them into
JSON-serialisable telemetry deltas (``get_telemetry``, with ``snapshot`` on connect) that
``app.py`` pushes to the browser over Socket.IO. Every topic is a parameter; an empty
topic disables the feature and hides its UI row. The parameters come from a config file
(see `tracker_config`) and the topics and frames can be switched at runtime with
``apply_settings``.

Geometry (paths, goals) may arrive in any TF frame. With ``earth_frame`` set (e.g.
``FP_ECEF`` on a Fixposition stack) poses are transformed into that ECEF frame through TF
and converted to lat/lon exactly; with it empty they go through ``utm_frame`` and
``utm.to_latlon``.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import utm

from ..utils.geodesy import ecef_to_latlon_array
from .tracker_config import (
    NODE_NAME,
    SETTING_DEFAULTS,
    TrackerConfigError,
    node_parameters,
    validate_settings,
)

try:
    import rclpy
    import rclpy.duration
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
    from geometry_msgs.msg import PoseArray, PoseStamped, TwistStamped, Vector3Stamped
    from nav2_msgs.action import (
        FollowGPSWaypoints,
        FollowWaypoints,
        NavigateThroughPoses,
    )
    from nav2_msgs.msg import BehaviorTreeLog, CollisionMonitorState, SpeedLimit
    from nav_msgs.msg import Odometry, Path
    from rcl_interfaces.msg import ParameterType
    from rcl_interfaces.srv import GetParameters
    from rclpy.exceptions import NameValidationException
    from rclpy.expand_topic_name import expand_topic_name
    from rclpy.node import Node
    from rclpy.parameter import Parameter, parameter_value_to_python
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from rclpy.validate_full_topic_name import validate_full_topic_name
    from ros2_numpy import numpify
    from sensor_msgs.msg import BatteryState, Imu, Joy, NavSatFix, Temperature
    from std_msgs.msg import Bool, Float32, Header, String, UInt64
    from tf2_msgs.msg import TFMessage
    from tf2_ros import TransformException
    from tf2_ros.buffer import Buffer
    from tf2_ros.transform_listener import TransformListener

    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False

RECOVERY_TIMEOUT = 5.0
TELEOP_TIMEOUT = 2.0
# crl_commander republishes plan and goal at 20 Hz while it has them and an *empty* plan
# while it has none; nav2 publishes once and never sends empties. Empties for this long
# drop the plan, and the goal if it went quiet too; silence alone clears nothing.
PLAN_STALE_TIMEOUT = 3.0
PATH_SUBSAMPLE = 10  # keep every n-th pose of long paths (plus the last one)
ROAD_PATH_SUBSAMPLE = 5
# A route is already sparse (road_follower spaces its waypoints ~3 m apart), so decimating it
# like a planner path would cut every corner: thin it only once it gets long.
SEQUENCE_MAX_POINTS = 200
SPEECH_HISTORY = 5  # spoken messages kept for the sidebar
LATLON_DIGITS = 7  # ~1 cm; keeps the telemetry JSON short
# Mission lists sent only when they change. Their callbacks replace the lists, never
# mutate them, so an identity check detects a change.
GEOMETRY = {
    "waypoints": "waypoints_gps",
    "sequence": "sequence_gps",
    "sequence_window": "sequence_window_gps",
    "road_path": "road_path_gps",
    "intersections": "intersections_gps",
}

# nav2_msgs/CollisionMonitorState action_type constants.
_COLLISION_ACTIONS: dict[int, str] = {
    0: "DO_NOTHING",
    1: "STOP",
    2: "SLOWDOWN",
    3: "APPROACH",
    4: "LIMIT",
}


def heading_from_yaw(yaw_rad: float) -> float:
    """ENU yaw (rad, CCW from east) -> compass heading (deg, CW from north)."""
    return round((90.0 - math.degrees(yaw_rad)) % 360.0, 1)


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def xyz_to_latlon(xyz: np.ndarray, to_ecef: np.ndarray | None) -> list[dict[str, float]]:
    """
    Points (N, 3) in some frame -> ``[{"lat", "lon"}, ...]``.

    ``to_ecef`` is the 4x4 matrix mapping the points' frame into ECEF (``None`` when the
    points already are ECEF).
    """
    pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if pts.size == 0:
        return []
    if to_ecef is not None:
        pts = pts @ to_ecef[:3, :3].T + to_ecef[:3, 3]
    lla = ecef_to_latlon_array(pts)
    return [
        {"lat": round(float(lat), LATLON_DIGITS), "lon": round(float(lon), LATLON_DIGITS)}
        for lat, lon, _ in lla
    ]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2.0 * 6371008.8 * math.asin(math.sqrt(a))


def subsample(points: list[Any], every: int) -> list[Any]:
    if len(points) <= every:
        return list(points)
    out = points[::every]
    if points[-1] is not out[-1]:
        out.append(points[-1])
    return out


class TrackerNode(Node if ROS_AVAILABLE else object):  # type: ignore[misc] # dynamic base class depending on optional rclpy availability; not statically resolvable
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        """
        ``config`` holds parameter values, e.g. from the viewer's ``--config`` file; values
        given with ``--ros-args`` still take precedence.
        """
        super().__init__(NODE_NAME)

        # Topics, frames, heading_type: tracker_config.SETTINGS. The trail keeps the last
        # trail_length fixes, trail_min_step m apart; a fix older than stale_after s is
        # flagged stale; the intersection thresholds (road_follower's) are drawn around the
        # active intersection.
        for name, default in node_parameters(config or {}).items():
            self.declare_parameter(name, default)

        self.battery_low_voltage: float = float(self.get_parameter("battery_low_voltage").value)
        self.trail_min_step: float = float(self.get_parameter("trail_min_step").value)
        self.trail_length: int = max(1, int(self.get_parameter("trail_length").value))
        self.stale_after: float = float(self.get_parameter("stale_after").value)
        self.intersection_thresholds = {
            "enter": float(self.get_parameter("intersection_enter_threshold").value),
            "exit": float(self.get_parameter("intersection_exit_threshold").value),
        }

        # Guards all state fields against concurrent access from ROS spin and broadcaster threads
        self._lock = threading.Lock()
        # Serialises apply_settings calls (web requests)
        self._reconfigure_lock = threading.Lock()
        with self._lock:
            self._reset_state_locked()

        self.tf_buffer = Buffer()
        if self.get_parameter("tf_static_only").value:
            # Every frame looked up is static, so /tf_static suffices; a TransformListener
            # would also digest /tf (TransformListener(static_only=True) is kilted-only).
            # Kept out of _tracker_subscriptions so apply_settings does not destroy it.
            self._tf_static_sub = self.create_subscription(
                TFMessage,
                "/tf_static",
                self._tf_static_callback,
                QoSProfile(
                    depth=100,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                    reliability=ReliabilityPolicy.RELIABLE,
                ),
            )
        else:
            self.tf_listener = TransformListener(self.tf_buffer, self)

        # Best effort matches both reliable and best-effort publishers (sensors, bags)
        self._qos_best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        # Latched publishers (sequence, intersections): receive the last message when starting late
        self._qos_latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self._tracker_subscriptions: list[Any] = []
        self._subscribe()
        # A plan and goal are volatile: a planner that exits takes them with it
        self.create_timer(1.0, self._drop_orphaned_plan)
        self.create_timer(1.0, self._retry_pending_latched)
        # The route_planner node whose parameters seed the viewer's planner toggles
        self.planner_node: str = self.get_parameter("planner_node").value
        self._planner_client = (
            self.create_client(GetParameters, f"{self.planner_node}/get_parameters")
            if self.planner_node
            else None
        )

        enabled = [k for k, v in self.enabled_features.items() if v]
        self.get_logger().info(
            f"Tracker ready: earth_frame={self.earth_frame!r}, utm_frame={self.utm_frame!r}, "
            f"enabled={enabled}"
        )

    def _reset_state_locked(self) -> None:
        """Forget all telemetry (at start and when the topics change); hold self._lock."""
        self.trail: deque[dict[str, float]] = deque(maxlen=self.trail_length)
        self._trail_total = 0  # fixes ever appended; the broadcast sends the new ones
        self._trail_full = True  # the next broadcast sends the whole trail
        self._sent_trail_total = 0
        self._sent_geometry: dict[str, Any] = {}
        self._last_fix_time: float | None = None
        self._stale_reported = False

        # Track which features are enabled (topic name is not empty)
        self.enabled_features: dict[str, bool] = {}

        self.current_waypoint = 0
        self.num_waypoints = 0
        self.waypoints_gps: list[dict[str, float]] = []
        self.sequence_gps: list[dict[str, float]] = []
        self.sequence_window_gps: list[dict[str, float]] = []
        self.road_path_gps: list[dict[str, float]] = []
        self.intersections_gps: list[dict[str, float]] = []
        self.active_intersection_gps: dict[str, float] | None = None
        self.goal_gps: dict[str, float] | None = None
        # Latched callback -> its last message that arrived before its TF (see _latched_latlon)
        self._pending_latched: dict[Callable[[Any], None], Any] = {}
        self._last_plan_time = 0.0  # last non-empty plan
        self._last_empty_plan_time = 0.0
        self._last_goal_time = 0.0
        self.pose_gps: dict[str, float] | None = None
        self.pose_ekf: dict[str, float] | None = None
        self.current_heading: float | None = None

        self.bus_voltage: float | None = None
        self.bus_current: float | None = None
        self.battery_percentage: float | None = None
        self.motors_enabled: bool | None = None
        self.estop_active: bool | None = None
        self.gps_fix_status: int | None = None
        self.teensy_temp: float | None = None
        self.temperatures: dict[str, float] = {}
        self.speed: float | None = None

        self.motor_error = 0
        self.speed_limit: dict[str, float | bool] | None = None
        self.collision_action: str | None = None
        self._last_recovery_time = 0.0
        self._last_teleop_time = 0.0
        self.nav_state: str | None = None
        self.follower_state: str | None = None
        self.speech_log: deque[dict[str, str]] = deque(maxlen=SPEECH_HISTORY)
        self.diagnostics: dict[str, Any] | None = None

        self._dirty = True  # start dirty so the first poll always emits

    # ------------------------------------------------------------------ subscriptions
    def _subscribe(self) -> None:
        """Subscribe to every configured topic and record the resulting feature flags."""
        self.earth_frame: str = self.get_parameter("earth_frame").value
        self.utm_frame: str = self.get_parameter("utm_frame").value
        qos_best_effort = self._qos_best_effort
        qos_latched = self._qos_latched
        features: dict[str, bool] = {}

        def subscribe(
            msg_type: type, topic: str, callback: Callable[..., Any], qos: int | QoSProfile
        ) -> None:
            self._tracker_subscriptions.append(
                self.create_subscription(msg_type, topic, callback, qos)
            )

        def subscribe_if_enabled(
            topic_param: str,
            msg_type: type,
            callback: Callable[..., Any],
            qos: int | QoSProfile = 10,
            feature_name: str | None = None,
        ) -> bool:
            topic = self.get_parameter(topic_param).value
            if topic:
                subscribe(msg_type, topic, callback, qos)
                if feature_name:
                    features[feature_name] = True
                return True
            if feature_name:
                features[feature_name] = False
            return False

        # ---------------------------------------------------------------- position / heading
        subscribe_if_enabled(
            "gps_fix_topic", NavSatFix, self._gps_callback, qos_best_effort, "gps_fix"
        )
        subscribe_if_enabled(
            "gps_filtered_topic", NavSatFix, self._ekf_callback, qos_best_effort, "gps_ekf"
        )

        heading_type = self.get_parameter("heading_type").value
        heading_topic = self.get_parameter("heading_topic").value
        if heading_topic:
            if heading_type == "yaw_vector3":
                subscribe(Vector3Stamped, heading_topic, self._yaw_vector_callback, qos_best_effort)
            elif heading_type == "odometry":
                subscribe(Odometry, heading_topic, self._odom_heading_callback, qos_best_effort)
            else:
                subscribe(Imu, heading_topic, self._azimuth_callback, qos_best_effort)
            features["heading"] = True
        else:
            subscribe_if_enabled(
                "azimuth_topic", Imu, self._azimuth_callback, qos_best_effort, "heading"
            )

        subscribe_if_enabled(
            "odom_topic", Odometry, self._odom_speed_callback, qos_best_effort, "speed"
        )

        # ---------------------------------------------------------------- hardware
        if subscribe_if_enabled(
            "battery_state_topic",
            BatteryState,
            self._battery_state_callback,
            qos_best_effort,
            "battery",
        ):
            features["battery_percentage"] = True
        else:
            features["battery_percentage"] = False
            subscribe_if_enabled(
                "bus_voltage_topic", Float32, self._voltage_callback, qos_best_effort, "battery"
            )
            subscribe_if_enabled(
                "bus_current_topic", Float32, self._current_callback, qos_best_effort
            )
        if not subscribe_if_enabled(
            "temperature_topic", Temperature, self._temperature_callback, qos_best_effort, "temp"
        ):
            subscribe_if_enabled(
                "teensy_temp_topic", Float32, self._temp_callback, qos_best_effort, "temp"
            )
        subscribe_if_enabled(
            "odrv_error_topic", UInt64, self._odrv_error_callback, qos_best_effort, "motor_error"
        )
        subscribe_if_enabled(
            "motors_enabled_topic", Bool, self._motors_callback, qos_best_effort, "motors"
        )
        subscribe_if_enabled("estop_topic", Bool, self._estop_callback, qos_best_effort, "estop")
        subscribe_if_enabled(
            "diagnostics_topic",
            DiagnosticArray,
            self._diagnostics_callback,
            qos_best_effort,
            "diagnostics",
        )

        # ---------------------------------------------------------------- navigation state
        subscribe_if_enabled(
            "speed_limit_topic",
            SpeedLimit,
            self._speed_limit_callback,
            qos_best_effort,
            "speed_limit",
        )
        subscribe_if_enabled(
            "collision_monitor_state_topic",
            CollisionMonitorState,
            self._collision_callback,
            qos_best_effort,
            "collision",
        )
        subscribe_if_enabled(
            "recovery_heartbeat_topic", Header, self._recovery_callback, qos_best_effort, "recovery"
        )
        if not subscribe_if_enabled(
            "commander_state_topic", String, self._commander_state_callback, 10, "nav_state"
        ):
            subscribe_if_enabled(
                "bt_log_topic", BehaviorTreeLog, self._bt_callback, qos_best_effort, "nav_state"
            )
        subscribe_if_enabled(
            "follower_state_topic",
            String,
            self._follower_state_callback,
            qos_latched,
            "follower_state",
        )
        teleop = subscribe_if_enabled(
            "teleop_topic", TwistStamped, self._teleop_callback, qos_best_effort, "teleop"
        )
        if subscribe_if_enabled("joy_topic", Joy, self._joy_callback, qos_best_effort) or teleop:
            features["teleop"] = True

        if subscribe_if_enabled(
            "speak_info_topic",
            String,
            lambda m: self._speech_callback(m, "info"),
            qos_best_effort,
            "speech",
        ):
            subscribe_if_enabled(
                "speak_warn_topic",
                String,
                lambda m: self._speech_callback(m, "warn"),
                qos_best_effort,
            )
            subscribe_if_enabled(
                "speak_error_topic",
                String,
                lambda m: self._speech_callback(m, "error"),
                qos_best_effort,
            )

        # ---------------------------------------------------------------- geometry
        subscribe_if_enabled("path_topic", Path, self._path_callback, 10, "path")
        # crl_commander publishes commander/goal volatile; a volatile subscriber also matches
        # latched publishers (e.g. /goal_waypoint), only without history.
        subscribe_if_enabled("goal_topic", PoseStamped, self._goal_callback, 10, "goal")
        subscribe_if_enabled(
            "sequence_path_topic", Path, self._sequence_path_callback, qos_latched, "sequence"
        )
        subscribe_if_enabled(
            "sequence_poses_topic",
            PoseArray,
            self._sequence_poses_callback,
            qos_latched,
            "sequence_window",
        )
        subscribe_if_enabled(
            "intersections_topic",
            PoseArray,
            self._intersections_callback,
            qos_latched,
            "intersections",
        )
        subscribe_if_enabled(
            "active_intersection_topic",
            PoseStamped,
            self._active_intersection_callback,
            qos_latched,
            "active_intersection",
        )
        subscribe_if_enabled("road_path_topic", Path, self._road_path_callback, 10, "road_path")

        subscribe_if_enabled(
            "nav_through_poses_feedback_topic",
            NavigateThroughPoses.Impl.FeedbackMessage,
            self._feedback_callback,
            10,
            "actions",
        )
        subscribe_if_enabled(
            "follow_gps_waypoints_feedback_topic",
            FollowGPSWaypoints.Impl.FeedbackMessage,
            self._feedback_callback,
            10,
        )
        subscribe_if_enabled(
            "follow_waypoints_feedback_topic",
            FollowWaypoints.Impl.FeedbackMessage,
            self._feedback_callback,
            10,
        )

        with self._lock:
            self.enabled_features = features
            self._dirty = True

    def settings(self) -> dict[str, str]:
        """Current topics, frames and heading_type (see ``tracker_config.SETTINGS``)."""
        return {name: self.get_parameter(name).value for name in SETTING_DEFAULTS}

    def planner_parameters(
        self, names: Sequence[str], timeout: float = 0.5
    ) -> dict[str, Any] | None:
        """
        Current values of *names* on `planner_node` (omitting any that are unset).

        ``None`` when the node is not on the graph or does not answer within *timeout*
        seconds, so a web request never waits on an absent planner.
        """
        client = self._planner_client
        if client is None or not client.service_is_ready():
            return None
        future = client.call_async(GetParameters.Request(names=list(names)))
        deadline = time.monotonic() + timeout
        while not future.done():  # the executor thread completes it
            if time.monotonic() > deadline:
                client.remove_pending_request(future)
                return None
            time.sleep(0.01)
        values = future.result().values
        return {
            name: parameter_value_to_python(value)
            for name, value in zip(names, values, strict=False)
            if value.type != ParameterType.PARAMETER_NOT_SET
        }

    def apply_settings(self, values: Mapping[str, Any]) -> bool:
        """
        Switch topics / frames at runtime: resubscribe and restart the telemetry.

        ``values`` may be a subset of `settings`. Everything is validated before
        anything changes. Returns whether anything changed.

        Raises
        ------
        TrackerConfigError
            On an unknown setting, a non-string value or an invalid topic name.

        """
        new = validate_settings(values)
        for name, topic in new.items():
            if not name.endswith("_topic") or not topic:
                continue
            try:
                validate_full_topic_name(
                    expand_topic_name(topic, self.get_name(), self.get_namespace())
                )
            except (ValueError, NameValidationException) as ex:
                raise TrackerConfigError(f"{name}: {ex}") from ex

        # Called from a Flask thread while the executor spins: creating and destroying
        # subscriptions wakes the executor, so this needs no hand-over (see the test).
        with self._reconfigure_lock:
            current = self.settings()
            changed = {name: value for name, value in new.items() if current[name] != value}
            if not changed:
                return False
            self.set_parameters([Parameter(name, value=value) for name, value in changed.items()])
            for sub in self._tracker_subscriptions:
                self.destroy_subscription(sub)
            self._tracker_subscriptions = []
            with self._lock:
                self._reset_state_locked()
            self._subscribe()
        enabled = [k for k, v in self.enabled_features.items() if v]
        self.get_logger().info(f"Tracker reconfigured: {changed}, enabled={enabled}")
        return True

    def clear_trail(self) -> int:
        """Forget the recorded trail; returns how many fixes were dropped."""
        with self._lock:
            dropped = len(self.trail)
            self.trail.clear()
            self._trail_full = True
            self._dirty = True
        return dropped

    def available_topics(self) -> dict[str, list[str]]:
        """Topics currently on the ROS graph -> their message types."""
        return {name: list(types) for name, types in self.get_topic_names_and_types()}

    # ------------------------------------------------------------------ telemetry snapshot
    def _build_status_locked(self) -> dict[str, Any]:
        """Build the status part of the telemetry; hold self._lock."""
        now = time.time()
        temp_max = None
        if self.temperatures:
            name, value = max(self.temperatures.items(), key=lambda kv: kv[1])
            temp_max = {"name": name, "value": value}
        return {
            "battery": {
                "voltage": self.bus_voltage,
                "current": self.bus_current,
                "percentage": self.battery_percentage,
                "low_voltage": self.battery_low_voltage,
            },
            "motors_enabled": self.motors_enabled,
            "estop_active": self.estop_active,
            "motor_error": self.motor_error,
            "gps_fix": self.gps_fix_status,
            "teensy_temp": self.teensy_temp,
            "temp_max": temp_max,
            "temperatures": dict(self.temperatures),
            "speed": self.speed,
            "speed_limit": dict(self.speed_limit) if self.speed_limit else None,
            "collision_action": self.collision_action,
            "recovery_active": self._last_recovery_time > 0
            and (now - self._last_recovery_time) < RECOVERY_TIMEOUT,
            "teleop_active": self._last_teleop_time > 0
            and (now - self._last_teleop_time) < TELEOP_TIMEOUT,
            "nav_state": self.nav_state,
            "follower_state": self.follower_state,
            "speech_log": [dict(entry) for entry in reversed(self.speech_log)],
            "diagnostics": dict(self.diagnostics) if self.diagnostics else None,
        }

    def get_telemetry(self) -> dict[str, Any] | None:
        """
        Telemetry for the periodic broadcast, or None when nothing changed.

        The mission geometry is included only when it changed since the last call and
        the trail as the fixes appended since then (``trail_append``); `snapshot`
        gives a newly connected browser the rest.
        """
        with self._lock:
            age, stale = self._fix_age_locked()
            # Emit once more when the fix goes stale so the UI can flag it
            if not self._dirty and not (stale and not self._stale_reported):
                return None
            self._dirty = False
            self._stale_reported = stale
            data = self._telemetry_locked(age, stale)
            new = self._trail_total - self._sent_trail_total
            if self._trail_full or new > len(self.trail):
                data["position"]["trail"] = list(self.trail)
            elif new:
                data["position"]["trail_append"] = list(self.trail)[-new:]
            self._trail_full = False
            self._sent_trail_total = self._trail_total
            for key, attr in GEOMETRY.items():
                value = getattr(self, attr)
                if value is not self._sent_geometry.get(key):
                    data["mission"][key] = list(value)
                    self._sent_geometry[key] = value
            return data

    def snapshot(self) -> dict[str, Any]:
        """The complete telemetry, for a browser that just connected (no state changes)."""
        with self._lock:
            data = self._telemetry_locked(*self._fix_age_locked())
            data["position"]["trail"] = list(self.trail)
            for key, attr in GEOMETRY.items():
                data["mission"][key] = list(getattr(self, attr))
            return data

    def _fix_age_locked(self) -> tuple[float | None, bool]:
        """Seconds since the last fix and whether it is stale; hold self._lock."""
        age = None if self._last_fix_time is None else time.time() - self._last_fix_time
        return age, age is not None and age > self.stale_after

    def _telemetry_locked(self, age: float | None, stale: bool) -> dict[str, Any]:
        """Telemetry without the trail and the mission geometry; hold self._lock."""
        return {
            "enabled_features": dict(self.enabled_features),
            "position": {
                "gps": dict(self.pose_gps) if self.pose_gps else {},
                "ekf": dict(self.pose_ekf) if self.pose_ekf else {},
                "goal": dict(self.goal_gps) if self.goal_gps else None,
                "fix_age": None if age is None else round(age, 1),
                "stale": stale,
                "stale_after": self.stale_after,
                "trail_total": self._trail_total,
                "trail_length": self.trail_length,
                "active_intersection": (
                    dict(self.active_intersection_gps) if self.active_intersection_gps else None
                ),
                "intersection_thresholds": dict(self.intersection_thresholds),
            },
            "mission": {
                "current_waypoint_index": self.current_waypoint,
            },
            "status": self._build_status_locked(),
        }

    # ------------------------------------------------------------------ geometry -> lat/lon
    def _tf_static_callback(self, msg: TFMessage) -> None:
        for t in msg.transforms:
            self.tf_buffer.set_transform_static(t, NODE_NAME)

    def _lookup_matrix(self, target: str, source: str) -> np.ndarray | None:
        """Latest 4x4 ``target <- source`` transform, or None (non-blocking)."""
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                target, source, rclpy.time.Time(), rclpy.duration.Duration(seconds=0)
            )
        except TransformException as ex:
            self.get_logger().info(
                f"Could not transform {target} <- {source}: {ex}", throttle_duration_sec=5.0
            )
            return None
        return numpify(tf_msg.transform)

    def _points_to_latlon(self, frame_id: str, xyz: np.ndarray) -> list[dict[str, float]] | None:
        """Points in ``frame_id`` -> lat/lon list, or None if the TF is not available yet."""
        if not len(xyz):
            return []
        if self.earth_frame:
            if frame_id == self.earth_frame:
                return xyz_to_latlon(xyz, None)
            m = self._lookup_matrix(self.earth_frame, frame_id)
            return None if m is None else xyz_to_latlon(xyz, m)

        # No earth_frame: UTM frame in TF, zone inferred from the current fix
        if frame_id != self.utm_frame:
            m = self._lookup_matrix(self.utm_frame, frame_id)
            if m is None:
                return None
            xyz = xyz @ m[:3, :3].T + m[:3, 3]
        with self._lock:
            ref_pos = self.pose_gps
        if ref_pos:
            _, _, zone_number, zone_letter = utm.from_latlon(ref_pos["lat"], ref_pos["lon"])
        else:
            zone_number, zone_letter = 33, "U"
        lat, lon = utm.to_latlon(xyz[:, 0], xyz[:, 1], zone_number, zone_letter, strict=False)
        return [
            {"lat": round(float(a), LATLON_DIGITS), "lon": round(float(b), LATLON_DIGITS)}
            for a, b in zip(lat, lon, strict=True)
        ]

    def _latched_latlon(
        self, callback: Callable[[Any], None], msg: Any, xyz: np.ndarray
    ) -> list[dict[str, float]] | None:
        """
        :meth:`_points_to_latlon` for a latched topic's *msg*: a latched topic never
        redelivers, so a message that beat its TF is kept for :meth:`_retry_pending_latched`.
        """
        pts = self._points_to_latlon(msg.header.frame_id, xyz)
        with self._lock:
            if pts is None:
                self._pending_latched[callback] = msg
            else:
                self._pending_latched.pop(callback, None)
        return pts

    def _retry_pending_latched(self) -> None:
        """Run the latched messages still waiting for their TF through their callbacks."""
        with self._lock:
            pending = list(self._pending_latched.items())
        for callback, msg in pending:
            callback(msg)

    @staticmethod
    def _poses_xyz(poses: list[Any]) -> np.ndarray:
        return np.array(
            [[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in poses], dtype=float
        ).reshape(-1, 3)

    # ------------------------------------------------------------------ callbacks: position
    @staticmethod
    def _has_position(msg: NavSatFix) -> bool:
        """False for a no-fix message (status < 0) or one whose lat/lon is NaN/inf."""
        return (
            msg.status.status >= 0 and math.isfinite(msg.latitude) and math.isfinite(msg.longitude)
        )

    def _gps_callback(self, msg: NavSatFix) -> None:
        with self._lock:
            self.gps_fix_status = int(msg.status.status)
            if not self._has_position(msg):
                self._dirty = True  # the UI still shows the fix status
                return
            first = self.pose_gps is None
            self.pose_gps = {"lat": msg.latitude, "lon": msg.longitude}
            if self.current_heading is not None:
                self.pose_gps["heading"] = self.current_heading
            self._last_fix_time = time.time()
            # One source feeds the trail: the filtered fix when its topic is on, else this one
            if not self.enabled_features.get("gps_ekf"):
                self._append_trail_locked(msg.latitude, msg.longitude)
            self._dirty = True
        if first:
            self.get_logger().info(f"First GPS fix received: {msg.latitude}, {msg.longitude}")

    def _ekf_callback(self, msg: NavSatFix) -> None:
        if not self._has_position(msg):
            return
        with self._lock:
            first = self.pose_ekf is None
            self.pose_ekf = {"lat": msg.latitude, "lon": msg.longitude}
            if self.current_heading is not None:
                self.pose_ekf["heading"] = self.current_heading
            self._last_fix_time = time.time()
            self._append_trail_locked(msg.latitude, msg.longitude)
            self._dirty = True
        if first:
            self.get_logger().info(f"First EKF pose received: {msg.latitude}, {msg.longitude}")

    def _append_trail_locked(self, lat: float, lon: float) -> None:
        """Append a fix to the trail if the robot moved at least trail_min_step metres."""
        if self.trail:
            last = self.trail[-1]
            if haversine_m(last["lat"], last["lon"], lat, lon) < self.trail_min_step:
                return
        self.trail.append({"lat": round(lat, LATLON_DIGITS), "lon": round(lon, LATLON_DIGITS)})
        self._trail_total += 1

    def _set_heading(self, heading: float) -> None:
        heading = round(heading, 1)
        with self._lock:
            if heading == self.current_heading:
                return
            self.current_heading = heading
            # Keep heading in sync with existing pose dicts immediately
            if self.pose_gps is not None:
                self.pose_gps["heading"] = heading
            if self.pose_ekf is not None:
                self.pose_ekf["heading"] = heading
            self._dirty = True

    def _azimuth_callback(self, msg: Imu) -> None:
        q = msg.orientation
        self._set_heading(heading_from_yaw(yaw_from_quaternion(q.x, q.y, q.z, q.w)))

    def _yaw_vector_callback(self, msg: Vector3Stamped) -> None:
        self._set_heading(heading_from_yaw(msg.vector.x))

    def _odom_heading_callback(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self._set_heading(heading_from_yaw(yaw_from_quaternion(q.x, q.y, q.z, q.w)))

    def _odom_speed_callback(self, msg: Odometry) -> None:
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        speed = round(math.sqrt(vx * vx + vy * vy), 2)
        with self._lock:
            self._dirty = self._dirty or speed != self.speed
            self.speed = speed

    # ------------------------------------------------------------------ callbacks: geometry
    def _drop_orphaned_plan(self) -> None:
        """
        Forget the path / goal once no node publishes them (planner stopped or restarted),
        or once the planner has been sending empty plans for PLAN_STALE_TIMEOUT (crl_commander
        with no goal: STOP, goal reached, goal aborted).
        """
        orphaned = {
            name: not topic or self.count_publishers(topic) == 0
            for name, topic in (
                ("path", self.get_parameter("path_topic").value),
                ("goal", self.get_parameter("goal_topic").value),
            )
        }
        now = time.time()
        with self._lock:
            stale = (
                self._last_empty_plan_time > self._last_plan_time
                and now - self._last_plan_time > PLAN_STALE_TIMEOUT
            )
            orphaned["path"] |= stale
            orphaned["goal"] |= stale and now - self._last_goal_time > PLAN_STALE_TIMEOUT
            if orphaned["path"] and self.waypoints_gps:
                self.waypoints_gps = []
                self.num_waypoints = self.current_waypoint = 0
                self._dirty = True
            if orphaned["goal"] and self.goal_gps:
                self.goal_gps = None
                self._dirty = True

    def _path_callback(self, msg: Path) -> None:
        if not msg.poses:  # cleared by _drop_orphaned_plan once empties persist
            with self._lock:
                self._last_empty_plan_time = time.time()
            return
        poses = subsample(msg.poses, PATH_SUBSAMPLE)
        waypoints = self._points_to_latlon(msg.header.frame_id, self._poses_xyz(poses))
        if waypoints is not None:
            with self._lock:
                # crl_commander republishes an unchanged plan at 20 Hz: resend only a new one
                if waypoints != self.waypoints_gps:
                    self.waypoints_gps = waypoints
                    self._dirty = True
                self.num_waypoints = len(msg.poses)
                self._last_plan_time = time.time()

    def _goal_callback(self, msg: PoseStamped) -> None:
        pts = self._points_to_latlon(msg.header.frame_id, self._poses_xyz([msg]))
        if pts:
            with self._lock:
                if pts[0] != self.goal_gps:
                    self.goal_gps = pts[0]
                    self._dirty = True
                self._last_goal_time = time.time()

    def _sequence_path_callback(self, msg: Path) -> None:
        poses = subsample(msg.poses, math.ceil(len(msg.poses) / SEQUENCE_MAX_POINTS) or 1)
        pts = self._latched_latlon(self._sequence_path_callback, msg, self._poses_xyz(poses))
        if pts is not None:
            with self._lock:
                self.sequence_gps = pts
                self._dirty = True

    def _pose_array_to(
        self, attr: str, callback: Callable[[PoseArray], None], msg: PoseArray
    ) -> None:
        xyz = np.array([[p.position.x, p.position.y, p.position.z] for p in msg.poses]).reshape(
            -1, 3
        )
        pts = self._latched_latlon(callback, msg, xyz)
        if pts is not None:
            self._set(**{attr: pts})

    def _sequence_poses_callback(self, msg: PoseArray) -> None:
        self._pose_array_to("sequence_window_gps", self._sequence_poses_callback, msg)

    def _intersections_callback(self, msg: PoseArray) -> None:
        self._pose_array_to("intersections_gps", self._intersections_callback, msg)

    def _active_intersection_callback(self, msg: PoseStamped) -> None:
        pts = (
            self._latched_latlon(self._active_intersection_callback, msg, self._poses_xyz([msg]))
            if msg.header.frame_id
            else []
        )
        if pts is None:
            return  # TF not ready; _retry_pending_latched tries it again
        with self._lock:
            self._pending_latched.pop(self._active_intersection_callback, None)  # also a clear
            self.active_intersection_gps = pts[0] if pts else None
            self._dirty = True

    def _road_path_callback(self, msg: Path) -> None:
        poses = subsample(msg.poses, ROAD_PATH_SUBSAMPLE)
        pts = self._points_to_latlon(msg.header.frame_id, self._poses_xyz(poses))
        if pts is not None:
            with self._lock:
                self.road_path_gps = pts
                self._dirty = True

    def _feedback_callback(
        self,
        msg: NavigateThroughPoses.Impl.FeedbackMessage
        | FollowWaypoints.Impl.FeedbackMessage
        | FollowGPSWaypoints.Impl.FeedbackMessage,
    ) -> None:
        """An ``<action>/_action/feedback`` message: the goal id plus the action's feedback."""
        feedback = msg.feedback
        with self._lock:
            if isinstance(feedback, NavigateThroughPoses.Feedback):
                self.current_waypoint = self.num_waypoints - feedback.number_of_poses_remaining
            else:
                self.current_waypoint = feedback.current_waypoint
            self._dirty = True

    # ------------------------------------------------------------------ callbacks: hardware
    def _set(self, **fields: Any) -> None:
        """Set telemetry attributes under the lock and mark the status dirty."""
        with self._lock:
            for name, value in fields.items():
                setattr(self, name, value)
            self._dirty = True

    def _voltage_callback(self, msg: Float32) -> None:
        self._set(bus_voltage=round(float(msg.data), 2))

    def _current_callback(self, msg: Float32) -> None:
        self._set(bus_current=round(float(msg.data), 2))

    def _battery_state_callback(self, msg: BatteryState) -> None:
        with self._lock:
            self.bus_voltage = round(float(msg.voltage), 2) if math.isfinite(msg.voltage) else None
            self.bus_current = round(float(msg.current), 2) if math.isfinite(msg.current) else None
            # sensor_msgs says 0..1; some drivers publish 0..100
            pct = float(msg.percentage)
            if math.isfinite(pct):
                self.battery_percentage = round(pct * 100.0 if pct <= 1.0 else pct, 1)
            else:
                self.battery_percentage = None
            self._dirty = True

    def _motors_callback(self, msg: Bool) -> None:
        self._set(motors_enabled=bool(msg.data))

    def _estop_callback(self, msg: Bool) -> None:
        with self._lock:
            changed = self.estop_active != bool(msg.data)
            self.estop_active = bool(msg.data)
            self._dirty = self._dirty or changed

    def _temp_callback(self, msg: Float32) -> None:
        self._set(teensy_temp=round(float(msg.data), 1))

    def _temperature_callback(self, msg: Temperature) -> None:
        with self._lock:
            self.temperatures[msg.header.frame_id or "temperature"] = round(
                float(msg.temperature), 1
            )
            self._dirty = True

    def _odrv_error_callback(self, msg: UInt64) -> None:
        self._set(motor_error=int(msg.data))

    def _diagnostics_callback(self, msg: DiagnosticArray) -> None:
        errors = [s for s in msg.status if s.level >= DiagnosticStatus.ERROR]
        warnings = [s for s in msg.status if s.level == DiagnosticStatus.WARN]
        worst = errors[0] if errors else (warnings[0] if warnings else None)
        summary = {
            "errors": len(errors),
            "warnings": len(warnings),
            "worst": {"name": worst.name, "message": worst.message} if worst else None,
        }
        with self._lock:
            if summary != self.diagnostics:
                self.diagnostics = summary
                self._dirty = True

    # ------------------------------------------------------------------ callbacks: navigation
    def _speed_limit_callback(self, msg: SpeedLimit) -> None:
        with self._lock:
            self.speed_limit = {
                "value": round(msg.speed_limit, 2),
                "percentage": bool(msg.percentage),
            }
            self._dirty = True

    def _collision_callback(self, msg: CollisionMonitorState) -> None:
        with self._lock:
            self.collision_action = _COLLISION_ACTIONS.get(msg.action_type, str(msg.action_type))
            self._dirty = True

    def _recovery_callback(self, _msg: Header) -> None:
        self._set(_last_recovery_time=time.time())

    def _teleop_callback(self, msg: TwistStamped) -> None:
        lv, av = msg.twist.linear, msg.twist.angular
        if any(v != 0.0 for v in (lv.x, lv.y, lv.z, av.x, av.y, av.z)):
            with self._lock:
                self._last_teleop_time = time.time()
                self._dirty = True

    def _joy_callback(self, msg: Joy) -> None:
        if any(abs(a) > 0.05 for a in msg.axes) or any(msg.buttons):
            with self._lock:
                self._last_teleop_time = time.time()
                self._dirty = True

    def _bt_callback(self, msg: BehaviorTreeLog) -> None:
        running = [e for e in msg.event_log if e.current_status == "RUNNING"]
        nav_state = running[-1].node_name if running else None
        with self._lock:
            self.nav_state = nav_state
            self._dirty = True

    def _commander_state_callback(self, msg: String) -> None:
        with self._lock:
            if msg.data != self.nav_state:
                self.nav_state = msg.data
                self._dirty = True

    def _follower_state_callback(self, msg: String) -> None:
        with self._lock:
            if msg.data != self.follower_state:
                self.follower_state = msg.data
                self._dirty = True

    def _speech_callback(self, msg: String, level: str) -> None:
        with self._lock:
            entry = {"level": level, "text": msg.data}
            # A message repeated back to back would just fill the history with itself
            if self.speech_log and self.speech_log[-1] == entry:
                return
            self.speech_log.append(entry)
            self._dirty = True
