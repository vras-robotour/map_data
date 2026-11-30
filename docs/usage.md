# General usage

This page covers the core CLI tools and ROS 2 nodes for parsing, inspecting, and publishing map data.

!!! note "ROS 2 requirement"
    ROS 2 is required for `osm_cloud`, `route_planner`, and the viewer's Tracker mode. The
    `create_mapdata` CLI, `map_data_info`, the `MapData` class, the path planning modules, and the
    rest of the interactive viewer work **standalone**.

## What gets downloaded

When `create_mapdata` or `MapData.run_all()` downloads OpenStreetMap (OSM) data, it sends a
single union query. The query goes to the Overpass API (a read-only OSM query service) and
covers the bounding box of the GPX waypoints:

```text
[out:json][timeout:170];way(bbox)->.w;(.w; .w >; .w <; node(bbox););out;
```

This retrieves:

- Every OSM way intersecting the bounding box.
- All constituent nodes of those ways.
- Relations that reference those ways.
- Standalone nodes inside the bounding box.

The downloaded data is filtered and classified into `roads_list`, `footways_list`, and
`barriers_list` according to the tag values in the CSV files in `parameters/`. Ways and nodes
whose tags do not match any configured category are discarded during parsing.

### Bounding box calculation

The query bounding box is derived from the minimum and maximum Universal Transverse Mercator
(UTM) coordinates of the GPX waypoints. It is expanded outward in all directions by
`grid_margin` (default `150 m` in `config/planner_defaults.yaml`). The four corner coordinates
are converted to World Geodetic System 1984 (WGS-84) latitude/longitude to form the Overpass
query bounding box `[min_lat, min_long, max_lat, max_long]`.

## Inspecting a .mapdata file

`map_data_info` prints these statistics about a `.mapdata` file:

- feature counts
- total footway distance
- covered area
- UTM zone
- the number of drawn annotations in the annotation store (`<stem>.annotations.json`)

Way edits are not counted, and the statistics are for the unedited map. Like `create_mapdata`
and `map_data_plan`, it takes a path or a name in `data/` (then `demo/`).

```bash
map_data_info coords.mapdata
```

Example output:

```text
========================================
MAP DATA STATISTICS: coords.mapdata
========================================
Source:      File: coords.gpx
UTM Zone:    33U
Bounds X:    [458200.0, 458900.0]
Bounds Y:    [5550100.0, 5550700.0]
Total Area:  420,000 m²
----------------------------------------
Roads:       12
Footways:    47
Barriers:    83
Total Footway Distance: 4823.6 m
Annotations: 3 (drawn annotations)
========================================
```

`map_data_info` is on PATH after `pip install -e .` or `colcon build`; after `uv sync`, run it
as `uv run map_data_info`.

With `--validate`, the tool checks the file for structural issues instead of printing
statistics. It checks for:

- missing metadata fields
- ways without geometry
- duplicate way IDs
- nodes missing from the node cache
- disconnected footway networks

It exits non-zero when issues are found, so it can be used as a pre-flight check in scripts:

```bash
map_data_info coords.mapdata --validate
```

## Parsing and creating files

`create_mapdata -d` builds a `.mapdata` file from a `.gpx` file. Without `-d`, it loads the
`.mapdata` file of the same name and saves it again in the current file format. It does not
reclassify the ways, so tag CSV edits need a new download.

### Command-line options

| Flag | Default | Description |
|------|---------|-------------|
| `-h, --help` | | Show help message and exit |
| `-f FILE, --file FILE` | `buchlovice.gpx` | GPX file (a path, or a name in the package's `data/` directory or the bundled `demo/`). Without `-d`, its `.mapdata` sibling is re-saved |
| `-d, --download` | `false` | Download fresh data from OSM within the waypoint bounds and parse it |
| `--cache` | `false` | Use the local OSM response cache (30-day expiry) |

### OSM caching

Downloaded OSM responses are cached locally. The cache key is a hash of the query, which includes
the bounding box. With `--cache`, `create_mapdata` reuses a matching response that is at most
30 days old (`OSM_CACHE_MAX_AGE = 30 days`) and does not query Overpass again.

### Output file location

When saving, `create_mapdata` writes the `.mapdata` file next to the input GPX file, replacing
the `.gpx` extension with `.mapdata`.

Download and parse OSM data for a GPX file:

```bash
create_mapdata -d -f coords.gpx
# or, in a sourced ROS 2 workspace:
ros2 run map_data create_mapdata -d -f coords.gpx
```

Rebuild after editing the tag CSVs (`--cache` skips the download when the cached response is still valid):

```bash
create_mapdata -d -f coords.gpx --cache
```

## Publishing a point cloud of footways, roads, and intersections

`osm_cloud` is a ROS 2 node that publishes a cost-aware point cloud around traversable ways.
The cloud is a `sensor_msgs/PointCloud2` on the configured grid topic (`osm_grid` via launch,
or `grid` on the node). The node can also publish intersections (the map's crossroads) as a
`geometry_msgs/PoseArray` and a `visualization_msgs/MarkerArray`.

When started without an input file (`mapdata_file` or `gpx_file`), `osm_cloud` logs an error
and idles instead of crashing. This prevents a tight restart loop under launch respawn.

Runtime changes to ROS 2 parameters are validated before they are applied. Invalid changes are
rejected (`SetParametersResult(successful=False)`).

### ROS 2 parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mapdata_file` | unset | `.mapdata` path, or a name in the package `data/` (then `demo/`). A missing file (or a failed `gpx_file` download) makes the node log the error and idle instead of respawning |
| `gpx_file` | unset | `.gpx` path or name, resolved like `mapdata_file` (used when `mapdata_file` is empty) |
| `grid_topic` | `grid` | Topic name for the published point cloud (`osm_grid` in `osm_cloud.launch.py`) |
| `intersections_topic` | `intersections` | Topic name for intersection poses (`PoseArray`) |
| `intersection_markers_topic` | `intersection_markers` | Topic name for intersection markers (`MarkerArray`) |
| `local_frame` | `map` | ROS 2 transform tree (TF) frame the grid and intersections are published in (`FP_ENU0` in `osm_grid.yaml`) |
| `utm_frame` | `utm` | TF frame name for UTM coordinates (`transform_mode` `tf` or `auto`) |
| `earth_frame` | `FP_ECEF` | Earth-Centered, Earth-Fixed (ECEF) TF frame used by `transform_mode: geodetic` |
| `transform_mode` | `tf` | Placement mode: `tf`, `auto`, or `geodetic`, described below the table (`geodetic` in `osm_grid.yaml`) |
| `annotations` | `auto` | Annotation store merged into `mapdata_file`: `auto` = `<map>.annotations.json` next to it, `none` = unedited map, or a file path |
| `exclude_highway` | `["steps"]` | `highway=` tag values dropped from the map (non-routable, so they receive no intersection rings); `[]` drops none |
| `traversability_file` | `""` | Traversability rule file deciding which ways are traversable (`""` = package default `config/traversability.yaml`). [Traversability rules warning](planning.md#traversability-rules). Must match `route_planner`'s file |
| `highway_types` | `["footway"]` | Way types the grid is drawn from: `footway`, `road`, or both. Must match `route_planner`'s `highway_types`. Unknown entries are dropped with a warning; a list with no known one (or `[]`) falls back to `["footway"]`. The parameter then reads as the types in use |
| `save_mapdata` | `false` | Save the generated `.mapdata` file when loading from a `.gpx` |
| `max_path_dist` | `1.0` | Maximum distance (m) from way centerlines at which grid cells receive a cost |
| `neighbor_cost` | `linear` | Cost falloff for cells near ways: `linear`, `quadratic`, or `zero` |
| `grid_res` | `0.25` | Grid resolution / point spacing (m) |
| `grid_max` | `[0.0, 0.0]` | Upper bounds of the local-frame grid (m); `[0, 0]` enables auto-calculation |
| `grid_min` | `[0.0, 0.0]` | Lower bounds of the local-frame grid (m); `[0, 0]` enables auto-calculation |
| `publish_intersections` | `false` | Whether to publish footway intersections (`true` in `osm_grid.yaml`) |
| `republish_period` | `0.0` | Periodic re-publish interval (s); `0.0` publishes once, latched (transient-local durability: late subscribers still get the last message), and on changes |

`transform_mode` places the grid in one of three ways:

- `tf` looks up `utm_frame -> local_frame` on `/tf_static`.
- `auto` calculates the local frame at the map center and broadcasts the static transform.
- `geodetic` converts UTM -> lat/lon -> ECEF and applies `earth_frame -> local_frame` from
  `/tf_static`. It is exact for Global Navigation Satellite System / Inertial Navigation System
  (GNSS/INS) stacks and is the default in `osm_grid.yaml`.

`ros2 param set` applies these parameters at runtime: `max_path_dist`, `neighbor_cost`,
`highway_types`, `grid_res`, `grid_min`, `grid_max` and `publish_intersections`. Each change
rebuilds and re-publishes the grid. A change that would make the grid's bounding box larger than
1e8 cells, a `highway_types` that selects no way of the map (neither `footway` nor `road`, or
only types the map has no ways of), or a `neighbor_cost` other than
`linear`, `quadratic` or `zero` is refused.

All other parameters are read at startup. Setting one is refused with `<name> is read at startup;
restart the node`.

### Static transform placement

`osm_cloud` listens to `/tf_static` for its placement transform rather than subscribing to
the high-rate `/tf` stream. When the placement transform changes (for example when a GNSS/INS
driver restarts with a new ENU0 origin), the grid and intersections are rebuilt and re-published
automatically. In `geodetic` mode, all-zero transforms (such as an uninitialized fusion fix)
are rejected and waited out.

### Launching

Run the node via its launch file:

```bash
ros2 launch map_data osm_cloud.launch.py \
    mapdata_file:=/path/to/coords.mapdata \
    grid_topic:=osm_grid
```

| Argument | Default | Description |
|----------|---------|-------------|
| `osm_grid_params` | `osm_grid.yaml` | Parameter file in `config/` (or path) with OSM grid parameters |
| `mapdata_path` | package share `data` | Directory where bare map filenames are resolved |
| `mapdata_file` | `""` | `.mapdata` filename (a path, else resolved in `mapdata_path`, then the package `demo/`; empty = value from `osm_grid_params`) |
| `gpx_file` | `""` | GPX fallback filename (a path, else resolved in `mapdata_path`, then the package `demo/`; empty = value from `osm_grid_params`) |
| `grid_topic` | `osm_grid` | Topic name for the published point cloud |
| `local_frame` | `""` | Override frame for the grid/intersections (empty = value from `osm_grid_params`) |
| `utm_frame` | `""` | Override UTM frame name (empty = from yaml) |
| `earth_frame` | `""` | Override ECEF frame name in `geodetic` mode (empty = from yaml) |
| `transform_mode` | `""` | Override placement mode: `tf`, `auto`, or `geodetic` (empty = from yaml) |
| `annotations` | `auto` | Annotation store merged into the map: `auto`, `none`, or file path |
| `traversability` | `""` | Traversability rule file deciding traversable ways (empty = from yaml) |
| `highway_types` | `""` | Way types drawn into the grid: `footway`, `road`, or `footway,road` (empty = from yaml) |
| `use_sim_time` | `false` | Use simulation time |
