#!/usr/bin/env python3

from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from launch import LaunchDescription
from map_data.utils.config import resolve_data_file
from map_data.utils.launch import flag, given, resolve_config_file, way_types


def launch_setup(context, *args, **kwargs):
    osm_grid_params = resolve_config_file(LaunchConfiguration("osm_grid_params").perform(context))

    mapdata_path = LaunchConfiguration("mapdata_path").perform(context)

    def in_mapdata_path(name: str) -> str:
        # Unresolved names go through as given; the node resolves them again and idles
        # with an error if they are missing.
        return str(resolve_data_file(name, mapdata_path) or name)

    # Forwarded only when set, so the yaml values apply otherwise (later sources win).
    optional_overrides = {
        **given(context, "mapdata_file", cast=in_mapdata_path),
        **given(context, "gpx_file", cast=in_mapdata_path),
        **given(context, "local_frame"),
        **given(context, "utm_frame"),
        **given(context, "earth_frame"),
        **given(context, "transform_mode"),
        **given(context, "traversability", "traversability_file"),
        **given(context, "highway_types", cast=way_types),
    }

    osm_cloud_node = Node(
        package="map_data",
        executable="osm_cloud",
        name="osm_cloud",
        output="screen",
        respawn=True,
        respawn_delay=1.0,
        parameters=[
            osm_grid_params,
            {
                "grid_topic": LaunchConfiguration("grid_topic"),
                # Always forwarded (default "auto"), so it overrides the yaml files.
                "annotations": LaunchConfiguration("annotations"),
                "use_sim_time": flag(LaunchConfiguration("use_sim_time").perform(context)),
                **optional_overrides,
            },
        ],
    )

    return [osm_cloud_node]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "mapdata_path",
                default_value=PathJoinSubstitution([FindPackageShare("map_data"), "data"]),
                description="Path to the directory with map data.",
            ),
            DeclareLaunchArgument(
                "mapdata_file",
                default_value="",
                description="File with preprocessed OSM map data.",
            ),
            DeclareLaunchArgument(
                "gpx_file",
                default_value="",
                description="File with gpx coords denoting area to be processed.",
            ),
            DeclareLaunchArgument(
                "grid_topic",
                default_value="osm_grid",
                description="Name of the topic to which the grid will be published.",
            ),
            DeclareLaunchArgument(
                "local_frame",
                default_value="",
                description="Frame the grid and intersections are published in "
                "(empty = value from osm_grid_params, e.g. FP_ENU0).",
            ),
            DeclareLaunchArgument(
                "utm_frame",
                default_value="",
                description="UTM frame name used by transform_mode 'tf'/'auto' "
                "(empty = from yaml).",
            ),
            DeclareLaunchArgument(
                "earth_frame",
                default_value="",
                description="ECEF frame name used by transform_mode 'geodetic' "
                "(empty = from yaml, e.g. FP_ECEF).",
            ),
            DeclareLaunchArgument(
                "transform_mode",
                default_value="",
                description="How map data is placed in local_frame: 'tf', 'auto' or 'geodetic' "
                "(empty = from yaml).",
            ),
            DeclareLaunchArgument(
                "annotations",
                default_value="auto",
                description="Annotation store merged into the map, as in route_planner: "
                "'auto' = <map>.annotations.json next to it, 'none' = the unedited map, or a "
                "path to a store file. The planner and this node must see the same map.",
            ),
            DeclareLaunchArgument(
                "traversability",
                default_value="",
                description="Tag rule file deciding which ways the robot may drive on "
                "(empty = the value from osm_grid_params, i.e. the package's "
                "config/traversability.yaml). Must match route_planner's.",
            ),
            DeclareLaunchArgument(
                "highway_types",
                default_value="",
                description="Way types the grid is drawn from: footway, road, or both "
                '("footway,road"); empty = the value from osm_grid_params. Match route_planner\'s.',
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use the simulation clock (/clock), as for a bag or a simulator.",
            ),
            DeclareLaunchArgument(
                "osm_grid_params",
                default_value="osm_grid.yaml",
                description="Path or name (in config/) of the yaml file with OSM grid parameters.",
            ),
            OpaqueFunction(function=launch_setup),
        ],
    )
