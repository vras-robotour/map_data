# Troubleshooting

## Overpass API errors

### Rate limiting (HTTP 429 / 404)

The Overpass API, a read-only OpenStreetMap (OSM) query service, enforces per-IP rate limits. If a request is rejected, `map_data` automatically backs off and retries on an alternate endpoint. If you see repeated failures in the log:

- Wait a few minutes before retrying.
- Avoid running multiple `create_mapdata` calls in parallel.
- Consider hosting a local [Overpass API instance](https://wiki.openstreetmap.org/wiki/Overpass_API/Installation) for high-volume use.

### Query timeout (HTTP 504)

Reduce the query area by using a shorter GPX route or decreasing `grid_margin` in `config/planner_defaults.yaml`. Overpass imposes a default query timeout, and very large bounding boxes (many kilometers across) may exceed it.

### No features returned

If `md.footways_list` or `md.roads_list` is empty after `run_all()`, the bounding box may be in an area with sparse OSM coverage. Verify the coverage on [openstreetmap.org](https://www.openstreetmap.org) before debugging the code.

---

## GPX parsing failures

### `MapData(coords="...", coords_type="file")` raises "No points (waypoints, tracks or routes) found"

`MapData` reads `<wpt>` elements if the file has any, otherwise falls back to `<trkpt>` (tracks) and then `<rtept>` (routes). Confirm the file contains at least one of these element types.

---

## Path planning returns `None`

### `GraphPlanner.plan()` returns `None`

The start or goal point could not be snapped to the road/footway graph. This happens when:

- The input waypoints are outside the loaded `.mapdata` bounding box.
- The requested `highway_types` (such as `["footway"]`) do not include ways that reach both endpoints.
- The two endpoints are in disconnected graph components.

Try widening the `highway_types` list to include `"road"` or check the map in the viewer to confirm that ways connect the two points.

### `ReplanPath.replan()` returns `None`

`ReplanPath.replan()` returns `None` and sets `failure_reason`:

- **`start_blocked` / `goal_blocked`:** the start or goal lies inside an obstacle with no free cell within 2 m. Move the waypoint or reduce `inflate_obstacles`.
- **`no_path`:** No collision-free path exists between waypoints given the current obstacle inflation. Try reducing `inflate_obstacles` (for example from `0.25` to `0.1`), adjusting `cell_size`, or verifying in the viewer that barrier polygons do not completely block the route.
- **`cancelled`:** The planning request was cancelled via `cancel_replan_backend()` or an action goal cancellation.

---

## Viewer issues

### Flask server fails to start

- Check that port `5000` is not already in use: `lsof -i :5000`.

### Tracker tab is missing

The tab appears only if `rclpy`, `nav2_msgs`, `diagnostic_msgs`, `tf2_ros` and `ros2_numpy` all import. Otherwise it is hidden silently. To fix it:

1. Build `ros2_numpy` from source.
2. Source the workspace (`source install/setup.bash`).
3. Check the imports with `python3 -c "import rclpy, nav2_msgs.msg, diagnostic_msgs.msg, ros2_numpy, tf2_ros"`.

### Viewer shows a blank map

The Leaflet tile layer requires internet access to load the OpenStreetMap basemap. The vector overlays (roads, footways, barriers) are served locally and will still appear. If the background is blank but features are visible, the tile server is unreachable from your network.

### Annotations not saving

The viewer saves edits to the annotation store (`<stem>.annotations.json`) next to the `.mapdata` file, for example `coords.annotations.json` for `coords.mapdata`. If that directory is read-only (such as inside a ROS 2 install prefix), saving fails. Run the viewer with `--data-dir` set to a writable directory, or copy the `.mapdata` file to a writable location first.

---

## ROS 2 node errors

### `create_mapdata` not found

The command is installed with the package. Standalone, `uv sync` or `pip install -e .` puts it on your `PATH`. In a ROS 2 workspace, create the workspace symlink for `map_data_interfaces` and build with `colcon`:

```bash
bash scripts/setup_ws.sh
colcon build --packages-up-to map_data
source install/setup.bash
```

After sourcing, run `ros2 run map_data create_mapdata ...`.

### `osm_cloud` does not publish

1. Check that a `.mapdata` file path is provided via the `mapdata_file` parameter or launch argument. If no input file is given, `osm_cloud` logs an error and idles.
2. Verify the placement frames are available in `/tf_static`. The node transforms the point cloud into `local_frame`, so it needs this transform:
    - `transform_mode: tf`: `utm -> local_frame`
    - `transform_mode: geodetic`: `earth_frame -> local_frame`

    Until the transform is available, the node logs `Failed to get ... transform` and publishes nothing. It picks up the transform as soon as it arrives on `/tf_static`.

3. Confirm the grid topic (`osm_grid` or `grid`) is present using `ros2 topic list`.

### `osm_cloud` publishes an empty cloud

If you see transform warnings, ensure the Global Navigation Satellite System / Inertial Navigation System (GNSS/INS) unit has achieved a valid Real-Time Kinematic (RTK) or fusion fix.

A Fixposition unit publishes `FP_ECEF -> FP_ENU0` as all zeros until it has a fusion fix. In `transform_mode: geodetic`, an all-zero transform puts the origin at the center of the Earth (-6378 km altitude), collapsing the map into a meter-wide box.

The node rejects all-zero transforms and waits for a valid transform on `/tf_static`. If the grid is empty while the map contains ways, it logs an error and does not publish.

---

## .mapdata file issues

### `MapData.load()` raises `ValueError` or `JSONDecodeError`

The file may be truncated, or in an unsupported format such as pickle. Regenerate the map with `create_mapdata -d -f <file>.gpx`. A pickle file is not valid UTF-8 JSON, so loading it raises `ValueError`.

### UTM zone boundary warning

If the log prints `Waypoints span multiple UTM zones (...)`, the map's bounding box crosses a Universal Transverse Mercator (UTM) zone boundary. Path planning still works, but geometry accuracy degrades near the boundary because all features are projected into a single UTM zone. For affected areas, consider splitting the route into segments that stay within one zone.
