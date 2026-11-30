# Changelog

## [4.2.0] — 2026-11-30

Existing `.mapdata` files and annotation stores keep loading. Exports now give split segments negative way ids with a `split_of` tag; exports made earlier keep their `"<id>:<index>"` ids and are not editable after upload until re-exported from the source map. Routes do not change. Rebuild the colcon workspace.

### Changed

- Docs: README, install steps (`uv run`, rosdep, the `ros2_numpy` clone, smoke-test path, ODbL notice), viewer, planner, REST API and data-format pages, and docstrings checked against the code and corrected; API pages no longer show Sphinx roles as raw text
- Viewer: the Traversability Rules dialog says the rules apply to both planner modes and the cost-grid overlay
- Docs: reworded for readability: shorter sentences, lists for list-like content, abbreviations expanded on first use, one term per concept
- Viewer: Catppuccin Mocha theme with AA contrast and one active-button style; the topbar wraps instead of hiding or cutting short the status, and narrow screens (768 px or less) show the map above a full-width sidebar
- Viewer: the cost-grid overlay uses a colour-blind-safe viridis ramp (purple to green) with a legend; start and goal markers are blue and orange with S/G labels, mid waypoints small white dots
- Viewer: a failed replan explains the reason in plain words under **Replan Path**, until the next replan or edit
- Viewer: every dialog has an accessible name and each layer row is one tab stop; Highway Costs labels are whole and linked to their inputs; the rules editor does not soft-wrap; tracker buttons and legend entries stay on one line; the static demo shows a short status, and an empty data directory gets a hint
- Viewer: **Export** gives each split segment its own negative way ID and a `split_of` tag, so the exported map can be uploaded and edited again and the graph planner still does not route across the split (older exports keep their `"<id>:<index>"` IDs)
- Viewer: `/api/fetch_area` and `/api/upload_gpx` refuse an out-of-range `grid_margin`, `obstacle_radius` or `buffer_widths` (a 0 m radius or width included, it leaves the way without geometry) and unknown `buffer_widths` keys with 400; an empty JSON body counts as `{}`; `/api/create_replan` without `sub_algorithm` lets `plan_route` derive it
- Viewer: GPX files name their creator "MapData Planner" like the Python side; `create_gpx_track` drops its unused `creator_name` parameter
- `route_planner`: `ros2 param set` refuses planner values every goal would fail with (unknown algorithm or way type, non-positive `cell_size`, ...); `osm_cloud` refuses a `highway_types` that selects no way of the map and an unknown `neighbor_cost`
- `osm_cloud.launch.py` declares and forwards `use_sim_time`
- `map_data_info` labels its count "drawn annotations"
- Docs: AA contrast for the light theme's syntax highlighting, links and footer, and for the dark theme's footer; identifiers in table cells no longer wrap, not even at a hyphen
- CI: the ROS job reports test coverage
- Performance: loading a map with annotations recomputes the crossroads once instead of after every pass (Stromovka 34 to 18 ms); RRT\* leaves obstacle checks of a steered point to its segment check (13-21 % faster); YAML is parsed with libyaml when installed; see PERF.md

### Fixed

- Viewer: deleting an added node that splits a way also undoes the split; deleting a detached split end survives a later change to the splits
- Viewer: a node added to a road or footway is placed at its own position in the edited way
- Viewer: an entered 0 is sent instead of the default, and an empty number field takes the server default
- Viewer: the cost grid covers all four corners of the box (part of it stayed transparent)
- Viewer Tracker: a latched route, waypoint window or intersection message that arrives before its TF is drawn once the transform is there; a plan or goal republished unchanged is not resent
- `route_planner`, `osm_cloud`: an empty `exclude_highway` or `highway_types` in a params file is accepted (`highway_types` falls back to `["footway"]` with a warning, and `ros2 param get` shows the fallback)
- `MapData`: a buffer width left out of `buffer_widths` takes the configured default instead of a hardcoded one
- Docs: the planning page's demo-route comment and the `route_planner.yaml` annotations note no longer cite wrong sources or counts

## [4.1.0] — 2026-11-29

Existing `.mapdata` files keep loading. Re-downloading a map changes the ids of merged multipolygon ways once, so re-check annotation edits on those ways afterwards. Grid routes can change slightly (obstacles burn every touched cell, the traversability rules apply to the grid).

### Changed

- Viewer: the PLANNER tab is disabled, with a tooltip saying why, until a `.mapdata` file is loaded; clearing the map leaves planner mode
- Grid planner (astar/rrt) blocks every cell an obstacle touches, of any geometry type, not only cells whose centre lies inside a polygon; some grid routes change and narrow gaps may close at coarse cell sizes
- Grid planner applies the traversability rules and `exclude_highway` like the graph planner (refused ways no longer lower cell costs or open barriers; rule costs are added, capped below the off-path cost); the grid still crosses refused ways as open ground; `route_planner` passes both to grid goals, and the viewer's cost-grid overlay uses the same rules, including the Planner's applied unsaved ones (`/api/cost_grid` takes an optional `traversability`); `PathGrid.fill`, `ReplanPath.fill_grid`/`fill_grid_lazily` take `traversability`
- Graph planner: a waypoint whose nearest edge is an isolated fragment snaps up to 5 m farther onto the network the other waypoints share instead of failing as unreachable; `RouteResult.snap_distances` and `route_planner`'s `goal_max_snap_distance` check use that snap (`GraphPlanner.snap_distances`)
- Merged multipolygon member chains get ids derived from their relation (`-(relation_id * 1000 + k)`), so edits on them survive a re-download (ids change once on the first re-download); `create_mapdata` warns when it overwrites a `.mapdata` that has an annotation store
- Tag tables: `tunnel=culvert` waterways and `building=roof` are no longer barriers; the `man_made`/`amenity` exemptions of `not_barrier_tags.csv` also apply to obstacle nodes
- `route_planner`: `~/goal` is subscribed volatile (reliable, depth 10), so default-QoS publishers connect and a respawn no longer replays a stale latched goal
- `route_planner`, `osm_cloud`: runtime changes to parameters read only at startup are refused (`<name> is read at startup; restart the node`); `osm_cloud` refuses all changes while still starting
- Auto-named route GPX files carry milliseconds (`route_YYYYmmdd-HHMMSS-mmm.gpx`); `route_planner`, `map_data_plan --save` and the viewer's wormhole share write GPX atomically
- Viewer: node edits (move, delete, add, split) on a MultiPolygon way are refused with 400 (a node delete on an unknown way answers 404); stored ones leave the way unchanged with a warning
- Viewer: Socket.IO is pinned to `async_mode="threading"`; saved maps are hard-linked into place and take the next free name if another process wrote the same name meanwhile
- Pre-commit runs ruff on the whole repo like CI; the docs and demo workflows also run on `config/**` (and the demo on all of `map_data/**`)
- Performance: Grid A* builds its step-cost tables once per grid instead of per leg (`grid_step_costs`, `grid_astar(costs=...)`); `apply_store` with moved nodes is ~4.5x faster; see PERF.md
### Fixed

- Viewer: OpenStreetMap tiles were blocked (403) because responses sent `Referrer-Policy: no-referrer`; now `strict-origin-when-cross-origin`, which still keeps paths and `access_token` out of cross-site requests; tiles load from `tile.openstreetmap.org` without the deprecated subdomains
- Grid A* checks for cancel during the search; a cancel took up to a whole leg (7 s measured), now ~0.1 s
- A malformed package `config/traversability.yaml` raises `TraversabilityError` instead of silently making every way traversable
- Moving or deleting a node of a MultiPolygon way made the whole map fail to load or dropped the way; areas with holes keep their holes after a node edit
- New synthetic node ids stay below the map's own negative ids, so edits on an exported map no longer fuse unrelated ways; deleting a negative node of an exported map is recorded
- `join_ways` junctions only paths drawn in the store, not merged relation chains across bridges and tunnels
- Annotation store locks are created atomically; a store quarantined during a read loads as empty instead of a 409
- Overpass: the slot wait understands the real busy status page of overpass-api.de and waits for the first free slot (it queried straight into a 429); a truncated status probe no longer aborts the download
- Tag-table CSVs: an empty table no longer crashes `MapData`, spaces around fields are stripped, blank lines are skipped and a malformed row names its file
- `MapData`: a waypoint area across the equator or the antimeridian raises a clear `ValueError` (it raised `OutOfRangeError`, or queried a strip around the whole globe)
- `map_data_info` resolves map names through `data/` and `demo/` like the other CLIs
- `osm_cloud`: a parameter change while waiting for TF at startup crashed the node; the grid-size cap (now 1e8 cells, checked only on grid size changes) rejected bounds auto mode already publishes and then blocked every later change
- `osm_cloud`: bare map names resolve like `route_planner`'s; a missing map, a failed Overpass download or a missing or malformed `traversability_file` logs and idles instead of respawn-looping; `osm_cloud.launch.py` no longer overrides yaml `mapdata_file`/`gpx_file` with empty launch arguments
- `route_planner`: a `NavSatFix` with `STATUS_NO_FIX` is no longer used as the start; cached graph planners are dropped when the map reloads
- `route_planner`, `osm_cloud`: Python logging is configured, so library logs (Overpass retries, RRT fallback, traversability summary) reach the console
- Viewer Tracker: Nav2 action feedback is subscribed as `<Action>.Impl.FeedbackMessage`, the type `_action/feedback` carries (the subscription never matched before)
- Viewer: in Tracker mode a way click could edit or delete it; mode switches now leave edit/delete mode and clear the selection, and the Changes, Hidden and Annotation panels stay hidden outside the Viewer; the draw toolbar no longer reappears in View mode after a Planner round trip
- Viewer: path-tool snapping worked only for the first path per page load; a new path also snaps to paths saved earlier in the same session
- Viewer: failed or unreachable way edits show the server's error and undo the local change (a failed node or polygon move is rolled back); the Changes panel is resynced from the server (no phantom undo rows), with one store fetch per edit
- Viewer: Clear cancels a map load in flight and leaves edit mode, and a superseded failed load no longer overwrites the status; an unreadable store gives one status message instead of two racing 409s
- Viewer: `/api/mapdata` ETag is salted per process, so a restarted or upgraded viewer no longer answers a stale 304
- Viewer: `/api/upload_gpx` answers 400 for a malformed GPX or invalid options instead of 500; wormhole share fails at once with the CLI's message when `wormhole send` exits early (was a 15 s wait), and cancel no longer races cleanup into a 500
- Viewer Tracker: mission lines and intersection rings are re-set only when their geometry changed (also fixes stale rings after a replan with the same count)

## [4.0.0] — 2026-11-01

Regenerate `.mapdata` files built by an earlier version: relation and fence parsing changed (see *Fixed*). Python 3.12 or newer is required.

### Added

- `scripts/setup_ws.sh`: symlinks the nested `map_data_interfaces` package into the colcon workspace
- `scripts/ros_smoke.sh`: ROS 2 runtime smoke test of `route_planner`, `osm_cloud` and the viewer on the demo map
- CI job that builds and tests in a `ros:jazzy` container and runs the smoke test; the docs build runs on pull requests
- `uv.lock`, `.python-version` (3.12) and a `dev` dependency group: `uv sync` installs the tools
- `parameters/anti_obstacle_tags.csv` is loaded: listed node tags never become obstacles
- Grid planner failure reasons `start_blocked`, `goal_blocked`, `cancelled` and `bad_parameter` (unknown algorithm, non-positive cell size)
- `map_data.edits`: annotation store IO and the way-edit pipeline, usable without the viewer
- `edit_mapdata()`: merge annotations and traversability rules into a map built from a GPX file
- Tracker setting `planner_node` (default `/route_planner`): the viewer's planner toggles start from that node's parameters; `/api/planner_defaults` reports `source` and `node`
- `create_mapdata --cache` to reuse the OSM response cache
- Small Stromovka `.mapdata` test fixture under `tests/data/` (OSM data, ODbL)
- Viewer accessibility: labels on inputs and icon buttons, keyboard-operable rows, higher text contrast

### Changed

- `map_data_viewer` bound beyond loopback without `MAP_DATA_ACCESS_TOKEN` uses a persistent token from `~/.config/map_data/access_token` and logs the URL to open; state-changing requests need `X-Requested-With` (or `X-Access-Token`) even without a token (`403` otherwise)
- Tracker telemetry sends paths, intersections and waypoints only when they change and the trail as appends, with coordinates rounded to 7 decimals (a 500-fix trail plus a route: ~45 KB per message down to a few KB); a connecting browser gets the full state. The viewer warns at startup when `simple-websocket` is missing (long-polling fallback)
- PlanRoute goal `simplify_path` and `smooth_path` are used as sent; `false` now turns them off. The node's parameters apply to `~/goal` goals only
- `route_planner` reads its planner parameters on every goal, so `ros2 param set` applies to the next one
- `config/planner_defaults.yaml` is the single source of grid planner defaults (`grid_defaults()`) for `ReplanPath`, `plan_route`, `map_data_plan`, `route_planner` and the viewer
- Viewer errors are JSON `{"error": message}` on every endpoint
- Viewer fetch and uploads never overwrite a map or reuse a leftover annotation store: they save under the next free name (`<name>_1.mapdata`, ...)
- An unreadable annotation store is moved aside and answered with 409 instead of being overwritten
- `osm_cloud` without `mapdata_file` or `gpx_file` logs an error and idles instead of exiting; GPX input gets the same annotation and traversability steps as `route_planner`
- `osm_cloud` builds grid cells only near the ways and deletes old intersection markers before re-publishing
- The OSM cache expires after 30 days or when the query changes; `create_mapdata` no longer uses it by default
- Planning grids snap a blocked start or goal to free space within 2 m and fail fast when they lie in disconnected regions
- A cancel that arrives before its plan starts still aborts it; cancelling a PlanRoute goal stops its grid search
- Viewer `create_replan` reports `status: "cancelled"` only for a cancel; invalid parameters are 400
- The viewer strips `access_token` from the URL after setting the cookie and shuts down cleanly on SIGINT/SIGTERM
- Atomic writes keep the file mode and fsync the file and its directory; used for traversability and tracker settings saves
- The tracker trail takes one GPS source (the filtered fix when enabled) and ignores no-fix messages
- `ReplanPath` cost attributes are lowercase: `highway_costs`, `surface_costs`, `path_cost_cap`, `default_off_path_cost`
- Store IO and the way-edit pipeline moved from `map_data.viewer.helpers` to `map_data.edits`
- Python >= 3.12 is declared in `pyproject.toml` and `setup.py`
- The coverage gate (72 %) runs in CI only; plain `pytest` and `colcon test` need no `pytest-cov`
- `package.xml` lists the launch, interface and message dependencies the nodes use
- `route_planner` fails a PlanRoute goal that arrives while another plan runs with reason `busy` instead of queueing it, so cancels and GNSS fixes always get a thread; a `~/goal` still waits its turn
- `map_data_plan`, `create_mapdata` and `route_planner` resolve map file names the same way: a path, then `data/`, then `demo/`
- The viewer's cost-grid overlay and blocked-ways list follow the *Plan on Footways/Roads* checkboxes (`allowed_ways`); empty means footways, as in the planner
- A wormhole transfer waits up to 10 minutes for the receiver
- The annotations of a map in a subfolder are stored next to the map, where the ROS nodes read them
- Pre-commit runs ruff and mypy from the locked uv environment
- `demo/buchlovice.mapdata` regenerated from current OSM data
- Faster planning: grid A* 1.3–1.9× per goal, RRT* about 1.5×, first graph build 18–37% (same routes); see `PERF.md`
- Viewer: the map reloads 2–4× faster after an edit (GeoJSON cached per geometry, crossroads recomputed once per edit pass)
- Viewer: large maps open faster: the changes panel builds 100 rows at a time, edit handles share one SVG renderer, mapdata and annotations load in parallel
- `osm_cloud` builds its point cloud about 35% faster with less peak memory; OSM parsing projects coordinates in one batch
- `scripts/bench/` benchmarks (planner, map loading, viewer API, frontend) with `--quick` runs, and `PERF.md` logs every kept and reverted attempt

### Fixed

- `fetch_area` applies the 25 km² limit to the downloaded box, margin included
- `create_mapdata` finds its default demo GPX in a source checkout
- Relation parsing: route relations are no longer merged into one way, relation tags only go to untagged outer members, and self-intersecting outers keep their holes
- Closed fences, walls, hedges, guard rails, kerbs, handrails, chains, ropes and cable or jersey barriers are rings, not filled areas
- The map's lat/lon box covers all four UTM corners; the UTM zone check compares zone letters correctly
- Tag overrides apply before the traversability rules
- Grid paths no longer cut through an obstacle on the leg from a requested point to the first grid cell
- RRT\* samples traversable cells at their centers
- Tracker collision action names match nav2's `CollisionMonitorState` (`DO_NOTHING`, `STOP`, `SLOWDOWN`, `APPROACH`, `LIMIT`)
- `helhest_jr.yaml`: `osm_cloud` `grid_topic` is `osm_grid`, matching the launch file
- The GPX upload writes its OSM cache next to the saved map, not into the working directory
- Overpass truncated reads are retried; `map_data_info` survives an unreadable annotation sidecar
- Viewer: stale responses are ignored, failed node moves roll back, only changed annotations are saved, a deleted added node re-anchors the nodes after it, tag overrides and hiding of split ways use the original way ID, and map text is escaped before it reaches the HTML
- The cost grid overlay shows the planner's own grid
- An empty multipolygon member role counts as `outer`
- Viewer annotations with a geometry other than `LineString`, `Polygon` or `MultiPolygon` (e.g. `Point`) are rejected with 400
- `plan_route` (and so a PlanRoute goal) rejects a negative or non-finite `inflate_obstacles` with `bad_parameter` instead of shrinking the obstacles
- `osm_cloud`: a rejected parameter change keeps the previously published grid and intersections
- Viewer way edits (split, add node, move nodes) reject an unknown way with 404 and a node not on the way with 400 instead of storing them
- Viewer: saving a dragged annotation no longer reports failure and rolls back after a successful save
- Closed fences, walls and hedges keep their closing side; moving or deleting one of their nodes no longer fills the enclosure
- Deleting the first or last node of a closed way keeps its node list closed for routing and the point cloud
- `create_mapdata` without `-d` re-saves to the file it loaded
- Way deletions, node moves and tag overrides keep the crossroads of drawn paths
- No false "multiple UTM zones" warning where two latitude bands meet
- An out-of-range or non-finite waypoint, or a `spacing` below 0.1 m, fails with `bad_parameter` instead of crashing `route_planner` or the CLI
- Viewer: a way's segment list no longer returns deleted segments or ways
- Viewer: a running fetch or GPX upload reserves its file name, so a concurrent upload cannot be overwritten
- Viewer: a non-ASCII access token works; a wrong one gets 401 instead of 500
- Viewer: search and Revert keep working after a split, node add, undo or redo; re-segmented ways respect hidden ways and filters
- Viewer: no stray node markers or planner waypoints left on the map, no edit handles after a View-mode split, and the robot stays hidden when its layer is off
- Viewer hardening: a node ID from a `.mapdata` file can no longer inject script (a non-integer one fails to load, 400 on upload); at most 4 wormhole transfers and 2 Overpass fetches run at once (429); JSON bodies over 10 MB get 413; an uploaded `.mapdata` is validated before it appears; responses carry `X-Frame-Options`, `nosniff`, `no-referrer` and `frame-ancestors 'none'`; the token-strip redirect stays on the site; the request log redacts `access_token`; a non-string `gpx` or `transfer_id` is 400. python-engineio 4.15.1, python-socketio 5.17.1, werkzeug 3.1.9 and mkdocs-material 9.8.0 for known advisories (mkdocstrings 1.0.8 for its pymdown-extensions 12)
- The packaging test checks undeclared imports (it could never fail)
- Docs pull-request builds no longer cancel a pending gh-pages deploy
- `route_planner` and `osm_cloud` refuse untrusted input: a goal may only read `.mapdata` from `data_dir` and write `.gpx` into `mission_dir`, at most 100 waypoints, non-finite or oversized values and transforms are rejected (`route_too_long`, `internal_error` instead of a crash), and `route_planner` respawns

### Removed

- `THUNDERFOREST_API_KEY` / `SEZNAM_API_KEY` are no longer read; no basemap used them (the viewer offers OpenStreetMap and Esri satellite)
- `map_data.viewer.tracker_config.topic_type`
- `data/*` is no longer installed into `share/map_data/data`, only the `demo/` map is: point `data_dir` or `mapdata_path` at the robot's maps
- `docs/dev/node_move_detach.md`; the node-move behavior is in [Data formats](data_formats.md)
- `PathGrid.grid`, `create_empty_grid`, `get_grid_2d`, `grid_segment_blocked` and `grid_astar(simplify_path=...)`
- `create_mapdata --no-cache` (the cache is opt-in with `--cache`), the `config_file` argument of `osm_cloud.launch.py` and the `osm_cloud` block of `helhest_jr.yaml`
- The OSM cache's separate bounding-box check (the query hash covers it)

## [3.2.0] — 2026-10-16

A minor version: faster grid planning, viewer and saving, plus planner fixes. `/api/cost_grid`
now returns an image instead of a point list.

### Changed

- Grid planning is faster: the cost grid queries the way KD-tree on all cores, the A\* inner
  loop is tighter, and the grid is only built once a leg actually hits an obstacle (an
  unobstructed route no longer pays ~1 s for it)
- The viewer converts coordinates to lon/lat in one vectorised call (opening or reloading a
  large map ~4x faster) and caches the edited map and the graph planner between replans
  (a graph replan drops from ~130 ms to ~3 ms)
- The **Show Cost Grid** overlay is one PNG image instead of a marker per cell;
  `/api/cost_grid` returns `{"image", "bounds"}`
- `.mapdata` files store way geometry at 6 decimals (micrometres) and save ~4x faster;
  files shrink ~30%. Older files load unchanged, the format version stays 1
- RRT\* falls back to Grid A\* on the same grid when it finds no path for a leg (not after a
  cancel)
- `plan_route(sub_algorithm=None)` derives the grid search from `algorithm`; an explicit
  `sub_algorithm` is honoured

### Fixed

- The viewer's **All terrain — A\*** ran RRT\*: an explicit `sub_algorithm="astar"` was
  overridden by `algorithm="rrt"`
- The grid planners returned `no_path` for a start or goal just outside the map edge (within
  `outside_map_tolerance`): the planning grid now always contains every waypoint
- The README and docs show a demo route that plans on the bundled demo map with the default
  planner

## [3.1.0] — 2026-10-01

A minor version: viewer undo/redo and fixes, no public API removed. Code importing private
helpers from `map_data.viewer.routes` must import them from the new submodules.

### Added

- Viewer undo/redo for map edits: Ctrl/Cmd+Z or the top-bar ↶ button undoes the newest entry
  in the Changes panel, Ctrl/Cmd+Shift+Z, Ctrl/Cmd+Y or ↷ re-applies it. Annotation shapes and
  hide/show are not covered

### Changed

- Viewer restyled: one slate palette for the top bar, sidebar, inputs and modals, the Geist
  typeface, visible keyboard focus, and plain-text planner buttons instead of emoji
- `map_data/viewer/routes.py` is now the `map_data/viewer/routes/` package (`common`, `files`,
  `annotations`, `ways`, `planning`, `sharing`) on the same single `viewer` blueprint
- RRT\* samples the whole box instead of a traversable cell with its own `UNIFORM_SAMPLE_RATE`
  rather than reusing `GOAL_SAMPLE_BIAS` (same 0.1 value)
- ruff enables the `RUF`, `C4` and `PT` rule families; mypy adds `check_untyped_defs`,
  `warn_unused_ignores` and `warn_redundant_casts`

### Fixed

- Every viewer endpoint taking a `file` resolves it through one validator: a path outside the
  data directory or a non-`.mapdata` name is a 400 and a missing file a 404, where mutating
  endpoints used to accept it and create a stray `.annotations.json`
- A second `create_app` call no longer re-initialises ROS or starts a second telemetry thread
- Viewer mode shortcuts no longer fire with Ctrl/Cmd/Alt held (Ctrl+F switched to Fetch mode)
- A deleted way no longer comes back when switching to the planner or searching, and a restored
  or re-shown way is drawn once: the old layer used to reappear on top, still highlighted

## [3.0.0] — 2026-09-21

A major version because public helpers and a config file are removed.

### Added

- `.mapdata` files carry a `format_version` marker (`FORMAT_VERSION` in
  `map_data/utils/serialization.py`, currently `1`). Files written before the marker load as
  before, a file from a newer version is rejected with a message naming both versions instead
  of half-loading, and every key of a stored way is optional on load (the `Way` defaults fill
  in), so a key added later does not break older files
- `plan_route()` and `route_planner` reject a start or goal more than
  `outside_map_tolerance` (100 m) outside the map's area with `start_outside_map` /
  `goal_outside_map` (any algorithm, checked before the snap distances; `route_planner` names
  the loaded file), so a wrong map file or a QR code for another map fails at once instead of
  planning towards the map's edge
- The viewer's tracker topics can be changed without a restart: **Topics…** in the Tracker
  sidebar resubscribes the running tracker and can save the topics back to its config file,
  comments kept (`GET`/`PUT /api/tracker/settings`). `map_data_viewer --config <file>` names
  that file, a ROS 2 parameter file with a `map_data_tracker` section. The default is the new
  `config/tracker.yaml`, which holds the built-in defaults, so nothing changes for existing setups
- `config/helhest_jr.yaml`: tracker topics of helhest-jr (`map_data_viewer --config config/helhest_jr.yaml`)
- Tracker `tf_static_only` (config file only, default `true`): frames are read from
  `/tf_static` alone. Set it to `false` when a frame above the robot is published on `/tf`,
  which costs a lot of CPU
- The Tracker sidebar keeps the last five speech messages instead of only the newest, so a
  message that scrolls by while you look elsewhere is still readable
- Tracker **Clear Trail**: drops the recorded trail on the node
  (`DELETE /api/tracker/trail`), so it stays gone instead of coming back with the next fix
- Planner **Start at robot**: with a robot position on the tracker's telemetry, the toggle
  pins waypoint 0 to the robot and refreshes it when **Replan Path** runs, so a route is
  planned from where the robot actually is instead of a clicked start
- `osm_cloud` takes a `highway_types` parameter (and `highway_types:=` launch
  argument), as `route_planner` does: the grid can be drawn from roads as well
  as footways, so it shows the network the graph planner routes on when roads
  are allowed. The default stays `["footway"]`
- The graph planner crosses walkable areas (closed `area=yes` or multipolygon ways,
  e.g. pedestrian squares) along the shortest path inside them, holes and concave
  corners respected, instead of walking their rim. Any network node on, inside or
  within 1 m of the area enters it; a waypoint inside an area is no longer snapped to
  its rim, and one snapped onto (or within 1 m of) an area crosses it from there. The crossings live with the area (`map_data.pathsolver.walkable_area`)
  and add no graph edges

### Removed

- `config/helhest.yaml`: helhest-jr is the only Fixposition robot, and its topics (tracker and
  `osm_cloud`) are in `config/helhest_jr.yaml`, now the default `config_file` of
  `osm_cloud.launch.py`
- Migrations for annotation stores written before v2 (`migrate_change_log()` and the legacy
  store normalization in `map_data/viewer/helpers.py`): a store from that era now loads as
  whatever it literally contains. Re-export such a map from a v2 viewer before upgrading
- `find_config()` (`map_data/utils/config.py`) and `save_mapdata()`
  (`map_data/utils/serialization.py`), each with a single caller; use `MapData.save()`
- The `requests` dependency (`python3-requests`). `map_data/utils/overpass.py` posts through
  `urllib.request` and identifies itself as `map_data/<version>`

### Changed

- `smooth_path` runs as a vectorized Jacobi sweep over the whole path instead of a scalar
  Gauss-Seidel triple loop: ~100x faster on a 1000-waypoint path (40 ms to 0.3 ms). Both
  schemes share the same fixed point, so the smoothed path is the same up to the stopping
  tolerance
- `/api/mapdata` serves the merged GeoJSON from a cache keyed on the `.mapdata` file's
  identity (mtime, size, inode) and a digest of the annotation store, so repeat calls no
  longer copy the map, re-apply every edit and rebuild the FeatureCollection. The response
  carries an `ETag` and honors `If-None-Match` with a 304. Any edit or a change to the file
  on disk invalidates the entry
- Loading a map for planning no longer `deepcopy`s it. `apply_annotations` copies the map
  shallowly and only the ways an edit touches, so an annotated map costs a copy of the edited
  ways instead of the whole node table
- The grid A* inner loop runs on plain Python floats and an `array("f")` of g scores instead
  of numpy scalars, and `math` replaces `np.sqrt` for the heuristic. Every g score is rounded
  back to float32, so the expansion order and the resulting path are bit-identical to before
- Obstacles are marked in the point grid by index range: each obstacle's bounds become a
  sub-block of the lattice and only that block is tested, instead of masking the whole grid
  once per obstacle
- The graph planner measures distances with `math.hypot` rather than `np.linalg.norm` (the
  A* heuristic, the snap costs and the spur collapse), and `latlon_to_utm_path` /
  `utm_path_to_latlon_pairs` convert whole arrays in one `utm` call instead of point by point
- `osm_cloud` queries its kd-tree in 2-D over all cores at once and splits ways with numpy
  instead of a per-node loop
- The viewer's tracker spins on the C++ `EventsExecutor` when the distro has it (measured 6 %
  vs 60 % CPU against a 250 Hz robot), falling back to `rclpy.spin`; TF comes from
  `/tf_static` only (see `tf_static_only`), and telemetry updates less often
- `route_planner` no longer blocks 0.5 s per goal waiting for the
  `earth_frame -> local_frame` transform: the lookup does not wait, the warning is throttled
  to 30 s, and the one-shot preload timer is destroyed instead of only cancelled
- CI pins ruff to 0.16.6 (matching `pyproject.toml` and `.pre-commit-config.yaml`), builds the
  docs with `--strict`, smoke-tests the demo on pull requests, and fails under 72 % coverage

### Fixed

- RRT* no longer samples from the module-global `random`. Every `RRTStar` gets its own
  `random.Random` (injectable as `RRTStar(..., rng=...)` / `ReplanPath(..., rng=...)`, or via a
  `seed` under `rrt:` in `config/planner_defaults.yaml`), so concurrent planners in different
  request threads cannot interleave each other's draws, a failing run can be replayed, and tests
  no longer have to seed the global stream
- Moving a node that several ways share now moves it for the planner the way the viewer draws
  it. Moves are stored per way, but the merged map resolved them per node id: the last
  override won, the other ways were dragged along in the graph and the junction survived.
  The merge (`apply_way_edits`) now gives the moved way its own copy of the node (a fresh
  negative id) and leaves the original where it was, so the junction is broken exactly where
  the viewer shows a gap; undoing the move joins it again. Nothing changes in the store
- Ways that meet on the map now meet in the graph. The graph planner connects ways by node id
  only, and an edit never produced a shared id by itself. The annotation merge now ends with
  `join_ways()`, which gives such ways a real node to meet at:
    - an **end node dragged onto another way** (within 5 m, `JOIN_DISTANCE_M`) joins it there:
      at a node of that way when one is within 1 m, else at a new node on the edge. Before, the
      end kept the junctions it had and gained none; since the shared-node fix above it was
      left loose
    - a **drawn path** joins every way it **crosses**, and a way that ends on it. Only its two
      ends were connected before, and only by the planner, so a path drawn across a footway
      showed a crossroad the planner could not turn at
    - splitting a drawn path that an export had baked into the map no longer cuts it off the
      network (the planner's own stitching skipped the `-18:1` style ids of its segments), and a
      path drawn on such a map no longer reuses the baked path's way id
  The junction is only added to the node lists, so no geometry moves; being real nodes, the
  junctions survive an export. The planner's own stitching of drawn-path ends stays for maps
  merged elsewhere and skips an end that is already a node of another way
- A junction node moved to the same spot (0.5 m) in every way that uses it stays one junction,
  instead of one copy per way lying on top of each other, unconnected
- A move in one way no longer leaks into the others: a way rebuilt for a deleted node or a
  split took a shared node's position from the way that had moved it, and a move recorded on a
  way deleted afterwards still moved the node for everyone
- `osm_cloud` published an empty grid that only a restart cured. A Fixposition unit without
  a fusion fix publishes `FP_ECEF -> FP_ENU0` as all zeros, and the node latched it at
  start-up: `utm_to_local_via_ecef` then worked at an altitude of -6378 km and collapsed the
  whole map into a metre-wide box, so no grid cell landed within `max_path_dist` of a way
  (7 of the last 25 field runs, `(0, 4)` or `(30, 4)` points, `FP_ENU0 origin at lat=180.0`
  in the log). Such a transform is now rejected and waited out; the `/tf_static` subscription
  is kept for the node's life, so a placement transform that arrives late or moves (the ENU0
  origin changes whenever the GNSS/INS driver restarts) rebuilds and re-publishes the grid and
  the intersections instead of needing the node restarted; and a grid that comes out empty over
  a map that has ways is logged as an error rather than latched onto every late subscriber
- The tracker kept showing a plan and goal that no longer existed. The plan and the goal are
  dropped once nothing publishes their topics (a planner that stopped or restarted), or once
  the planner has been sending empty plans for 3 s (`PLAN_STALE_TIMEOUT`) — crl_commander
  republishes at 20 Hz and publishes an empty plan while it has no goal, so STOP, goal reached
  and goal aborted all clear the display. Silence alone never clears anything, so a
  publish-once planner (nav2) keeps its plan
- The tracker drew no high-level route on helhest-jr: `config/helhest_jr.yaml` pointed
  `sequence_path_topic` at `/crl_commander/goal_sequence`, which the commander only publishes
  in SEQUENCE mode, while `road_follower` drives it goal by goal. It now reads
  `/road_follower/route_path`, the route actually being followed whatever its source. A route
  is also no longer decimated to every 10th pose (which cut every corner of a waypoint route);
  it is thinned only above 200 poses
- The viewer's telemetry Socket.IO connection failed with `property 'session' of
  'RequestContext' object has no setter` on Flask 3.0.2 with Flask-SocketIO 5.3 (Ubuntu
  24.04 packages), so the tracker received nothing. The Socket.IO server no longer manages
  a Flask session
- Route relations (hiking, bike, bus) are no longer merged like multipolygons.
  Their member ways were chained into one negative-id way carrying every
  member's tags, so a single bridge or stairs member made the whole route
  non-traversable and the planner avoided kilometres of ordinary footway. Only
  `multipolygon` and `boundary` relations are merged now. Existing `.mapdata`
  files keep the merged ways until they are parsed again

## [2.0.0] — 2026-09-13

A major version because node parameters and public helpers are removed.

### Removed

- `osm_cloud`: the `auto_utm` and `utm_to_local` parameters and the
  `publish_static_tf` launch argument; `transform_mode` covers them
- `MapData`: the `flip` and `current_robot_position` arguments and
  `exclude_ways()`; use `apply_traversability(TraversabilityRules().extend(...))`.
  The nodes' `exclude_highway` parameter is unchanged
- `utils.gpx`: `parse_path`, `parse_gpx_file`, `parse_yaml_file`,
  `convert_waypoint` and `utm_path_to_latlon`. `MapData` reads GPX itself; YAML
  waypoint files are no longer accepted
- The `python -m map_data.pathsolver.replan` CLI and its matplotlib visualizer;
  `map_data_plan` is the offline planner
- `Way.to_pcd_points` and `utils.points_to_graph_points`
- `TraversabilityRules.describe`, `summary` and `edge_factor`,
  `OverpassClient.query`, and `utils.launch.package_config_dir` (now
  `utils.config.package_share`)
- The `tqdm` and `matplotlib` dependencies

### Changed

- RRT*runs as Informed RRT*: once a path is found it keeps improving it for up
  to `rrt.improve_iter` (200) iterations, sampling the informed ellipse with an
  adaptive rewiring radius. The settings live in a new `rrt:` section of
  `config/planner_defaults.yaml`
- Grid A*and RRT* paths are simplified once, over the whole route, instead of
  per segment and then again at the end
- Obstacles are rasterised with `shapely.contains_xy`; the demo map's grid is
  identical
- Viewer: collapsible panels are native `<details>` (the whole header toggles),
  the wormhole share dialog is a Bootstrap modal, and the duplicated frontend
  and route code is consolidated
- Annotation stores in legacy formats are normalised once, when loaded

### Fixed

- Crossroad detection no longer invents junctions where one corridor is mapped
  twice. A node was a crossroad when several ways used it, so a cycleway or an
  annotated path drawn along an existing footway — which reuses its node ids —
  made a junction of every node of the shared run. A node is now a crossroad
  when more than two *distinct* neighbouring nodes leave it: two ways passing
  between the same neighbours are one path, three directions are a fork. On the
  full Stromovka map this drops 64 junctions, every one of them mid-corridor
- Roads take part in crossroad detection. Only footways were considered, so a
  footway meeting a service road was not a junction at all and the same physical
  junction was found or missed depending on how the through way happened to be
  tagged — 93 of them on the full Stromovka map, 42 on one drawn road alone.
  This matters now that the graph planner routes over roads
  (``highway_types: [footway, road]``)
- The geometric detector used for annotated paths matches centre line against
  centre line. It tested the drawn line against the other way's *buffered*
  geometry, which yields the stretch of line inside a 3 m (footway) or 7 m
  (road) corridor rather than a crossing: a path merely running alongside a way
  reported a junction it never reaches, every real crossing was placed half a
  corridor — up to 3.5 m, most of the follower's 5 m enter radius — from where
  it happens, and the T-junction tolerance reached half a corridor too far.
  ``MapData.centre_line`` rebuilds the unbuffered line from a way's node ids
- ``MapData.load`` recomputes the node-based crossroads instead of trusting the
  ones in the file, so a ``.mapdata`` written by an older version is corrected
  on load; crossroads that cannot be recomputed from node ids (an annotated
  path's) are kept as saved

## [1.4.0] — 2026-09-12

### Added

- Traversability rules: `config/traversability.yaml` decides from OSM tags which
  ways the robot may drive on (first matching rule wins, each with a `reason` the
  operator sees in the node log) and what they cost. `MapData` applies the rules
  when a map is loaded for planning — `exclude_ways` is now the shortcut for
  rules that only deny `highway` values — and `GraphPlanner` weighs its edges by
  the same highway/surface cost tables as the grid planner through the shared
  `pathsolver.way_cost` helper, while the reported route length stays geometric.
  The file is selectable per run (`traversability_file` parameter,
  `traversability:=`, `--traversability`) and is part of the map and planner
  cache keys, mtime included
- Offline route planning: `map_data.pathsolver.route.plan_route` (the Planner
  screen's graph/grid planning as a library call, with `densify`, failure reasons
  and snap distances), `map_data.annotations` (annotation-store merge without the
  web app, `load_mapdata_with_annotations`), the `map_data_plan` CLI, the
  `route_planner` ROS 2 action server with the new `map_data_interfaces`
  package (`PlanRoute.action`), `route_planner.launch.py`, `GraphPlanner.snap_distance`
  and `gpx.create_gpx_track`. The viewer's `/api/create_replan` now delegates to
  `plan_route` and reports a `reason` on failure
- `config/route_planner.yaml`: every `route_planner` parameter in one documented
  file, loaded by `route_planner.launch.py` (`params_file:=` takes an absolute
  path or a name in `config/`). The launch arguments now default to empty and are
  applied on top of the file, so an argument left unset keeps the file's value;
  `highway_types:=footway,road` lets the graph planner use roads as well as
  footways. `map_data.utils.launch` holds the argument helpers
- `keep_goal` (default on) ends a route at the requested goal itself rather than
  at its projection onto the network, which can be tens of metres short; the
  final off-network leg is densified like the rest. The goal has its own snap
  limit (`goal_max_snap_distance`, 30 m, failing with `snap_too_far`) separate
  from the start's 100 m, which is the robot's own fix
- `exclude_highway` (default `steps`): stairs stay in the saved map for the
  viewer, but `MapData.exclude_ways` drops them at load time and `GraphPlanner`
  filters them for callers passing a raw map, so no route is ever planned over
  them
- Explicit annotations switch — `--annotations auto|none|FILE` and the
  `annotations` parameter — because a store may delete a large part of the map
  (Stromovka's deletes 838 ways) and planning has to be able to opt out of it
- Goal QR codes for Robotour: `map_data.utils.qr` encodes a goal as a geo URI,
  and the viewer serves one per waypoint (`/api/qr`, `/api/qr.svg`) with a
  full-screen modal and PNG download
- `osm_cloud` geodetic placement of map data via the ECEF → local TF: new
  `transform_mode` (`tf` | `auto` | `geodetic`) and `earth_frame` parameters. In
  geodetic mode UTM points are converted to lat/lon → ECEF and placed in
  `local_frame` through the `earth_frame` → `local_frame` transform (`FP_ECEF` →
  `FP_ENU0` on Helhest), which is exact where a UTM translation is off by grid
  convergence (5–8 m per km). Grid bounds use all four UTM corners and the frames
  are launch arguments
- Latched `osm_cloud` publishing (the grid and intersections are published once
  at start-up and after parameter rebuilds via transient-local publishers;
  `republish_period` restores periodic re-publishing) and
  `MapData.geometric_intersections()`, which finds crossings and endpoint
  T-junctions geometrically so that annotated viewer paths — which share no OSM
  node ids and were therefore invisible to node-based detection — reach export
  and `osm_cloud` as crossroads
- Viewer tracker for the Helhest field stack: poses in any TF frame are converted
  to lat/lon through `earth_frame` (ECEF) instead of requiring a `utm` frame; new
  inputs `BatteryState`, `Temperature`, e-stop `Bool`, `DiagnosticArray`, `Joy`,
  crl_commander state string, `road_follower` state, goal (`PoseStamped`),
  waypoint sequence (`Path`/`PoseArray`) and visual road path; heading from
  `Imu`, `Vector3Stamped` yaw or `Odometry` (`heading_type`). The sidebar gained
  E-Stop / Follower / Diagnostics rows and battery percentage; the map draws the
  sequence (blue), road path (cyan) and goal (orange). `config/helhest.yaml`
  now targets this stack (verified against the Stromovka bags)
- Tracker map: `osm_cloud` intersections, the `road_follower` active
  intersection with its enter/exit radii, the follower's waypoint window,
  a robot trail and a fix-age / stale indicator; the sidebar has a map legend
- `geodesy.ecef_to_latlon_array`
- Documentation: offline route planning, the `route_planner` config file, the
  traversability rules and the cost tables the graph planner now shares, and the
  goal QR codes

### Changed

- `route_planner` preloads the map and caches its graph planners, converts ECEF
  in a vectorised form and subscribes to static TF only, so a plan request no
  longer pays for the map on every call
- `setup.py` installs `.mapdata` files and annotation stores, so a planning node
  finds its map in an installed workspace
- `data/` is no longer tracked (the directory is kept): local working datasets do
  not belong in the package
- `config/helhest.yaml` uses the real crl_commander topic names, and the
  follower threshold now lives in `road_and_gps_follower.yaml`
- Nodes log through `warning()`; on Kilted `warn()` shares one caller id, which
  collapses distinct warnings into one throttled message
- Repo hygiene: the stale `todo_fixes_plan.md` is gone, the unused
  `python3-joblib` dependency is dropped from `package.xml`, `.mypy_cache/` is
  ignored, and a test now asserts that the version stays in step across
  `pyproject.toml`, `package.xml`, `map_data_interfaces/package.xml` and
  `CITATION.cff` and that the released version has a dated changelog section

### Fixed

- `GraphPlanner.plan()` re-inserted the raw clicked coordinate at both ends of
  every segment, so each via point became a degenerate out-and-back off the
  network. It now returns on-network points only and collapses coincident
  vertices and sub-metre spurs — a 900 m loop goes from 49 to 37 vertices —
  while `keep_start` (`start_from_robot`) still keeps waypoint 0 verbatim,
  because planning from the robot's pose has to begin where the robot is
- `annotations`: `apply_added_nodes` inserts each added node after its anchor
  instead of at a running offset, so added nodes land in the right place when a
  map is loaded for planning
- The viewer re-maps segment annotations when a way's split points change
- The viewer's sidebar mode panels scroll when their body is too long: as
  `flex:1` children `min-height:auto` let them grow past the sidebar and `#main`
  clipped the overflow, leaving the bottom of the planner unreachable
- `osm_cloud` no longer clips intersections to the auto grid bounds: those bounds
  come from the map's query bbox, but ways crossing it are downloaded whole, so
  crossroads on the route were silently dropped
- `osm_cloud` loads the same map as the planner (annotations, `exclude_highway`);
  a junction on a retagged or deleted way published a ring nothing routes over
- Two field fixes ported from the robot: `TransformListener(..., spin_thread=True)`
  so TF lookups do not depend on the node's own executor, and the `utm_to_local`
  parameter reshaped to 4×4 — a flat 16-element list otherwise breaks every
  transform
- Goal codes are served as vectors (`/api/qr.svg`) and the modal caption renders
  as HTML
- CI: the OpenCV runtime dependency is declared and the new mypy errors are fixed

## [1.3.0] — 2026-08-24

### Security

- Fixed two stored-XSS vectors in the viewer: virtual way IDs are now strictly
  validated server-side (`<int>` or `<int>:<int>` only) before being stored in
  the annotation store or change log, the changes/hidden panels build rows via
  DOM APIs instead of inline `onclick` strings, and `escHtml` escapes quotes so
  attribute-context interpolation (e.g. the tag editor's `value="..."`) cannot
  break out
- CSRF protection for cookie-based auth: with `MAP_DATA_ACCESS_TOKEN` set, the
  cookie alone now authenticates only safe methods — state-changing requests
  must carry the `X-Requested-With` header (attached automatically by the
  viewer's same-origin fetches) or the token header/query parameter; threat
  model documented in the viewer docs
- Request bodies are capped at 100 MB (`MAX_CONTENT_LENGTH`), so an oversized
  upload can no longer fill the data directory
- `cost_grid` and `create_replan` validate every client parameter up front
  (bbox sanity, cell budget of at most `MAX_GRID_CELLS`, numeric ranges for
  `cell_size`/`inflate_obstacles`/`grid_cost_weight`, cost-dict shapes, path
  points within UTM-supported ranges), closing a compute-DoS lever and turning
  deep planner 500s into clean 400s

### Fixed

- Annotation edits no longer race: a shared `annotation_store` context manager
  holds the per-file lock across the whole load → mutate → save cycle in all
  16 mutating viewer routes, fixing lost updates between concurrent editors
  and duplicate synthetic node IDs from concurrent `add_way_node` calls
- `GraphPlanner` applies annotation splits per way in descending segment order
  (junctions no longer land between the wrong nodes when one way is split in
  several places) and splices into per-planner node-list copies instead of
  mutating the shared `MapData` (a second planner on the same map no longer
  raises `KeyError`)
- `grid_astar` diagonal moves require both edge-adjacent cells to be free, so
  paths can no longer cut through the corner where two blocked cells touch;
  grid cells are sampled at their centers, removing the half-cell
  obstacle-membership bias
- Douglas–Peucker simplification in `replan`/`grid_astar` collision-checks
  every shortcut it introduces and keeps the original vertices where a chord
  would cross an obstacle
- RRT* rewiring propagates cost changes to descendants and keeps the informed
  ellipse synced with the goal's true cost, instead of sampling from a stale,
  oversized ellipse
- `GraphPlanner.plan()` returns `None` for fewer than two waypoints (per its
  documented contract) and rejects waypoints farther than a configurable
  `max_snap_distance` (default 100 m) from the network instead of silently
  snapping to an arbitrarily distant edge
- GPX/YAML parsing forces every waypoint into the first point's UTM zone, so a
  route crossing a zone boundary no longer produces a ~400 km easting
  discontinuity
- Overpass HTTP-200 error bodies (a `remark` runtime error or an HTML page
  from a busy mirror) now rotate to the next mirror and retry like server
  errors instead of crashing the fetch; unparseable bodies — including a
  corrupt cached response — degrade gracefully
- OSM relation inner rings are subtracted from the outer polygons, so
  courtyards and islands are no longer covered by the merged barrier; member
  ways consumed by a relation merge are dropped from the parse, eliminating
  duplicated barrier geometry
- Degenerate OSM ways (too few coordinates for their geometry type) are
  skipped with a warning instead of aborting the whole parse
- `.mapdata` and OSM-cache writes are atomic (temp file + `os.replace`), so a
  crash or full disk mid-save can no longer truncate a previously good file
- `map_data_info` reports the footway centerline length instead of the
  buffered-polygon perimeter (which was roughly double the walked distance)
- `MapData` accepts a 1-D `current_robot_position` and reconciles its
  elevation column against the waypoints; `_csv_to_dict` handles single-row
  CSVs; loaded instances restore the `points` attribute
- Viewer: `cancel_replan`, `create_wormhole`, and `cancel_wormhole` return a
  clean 400 on a missing/non-JSON body (previously an unhandled 500); the two
  cancel endpoints also 400 on a missing `transfer_id`
- Abandoned fetch tasks are swept from the registry after the 60 s retention
  window on every new fetch; cancelled replan transfer IDs are discarded on
  entry and exit, so a late cancel cannot poison the next replan with the
  same transfer ID

### Added

- Regression tests for every fix above plus coverage for the previously
  untested riskiest paths: Overpass body-level failures, `GraphPlanner`
  annotation splicing, the auth/CSRF gate, `cost_grid`/`create_replan`
  validation, `upload_mapdata`, native export, mocked wormhole transfers,
  `info.get_stats`, `combine_ways` backward-prepend and closed-ring merges,
  grid A* cost-weighting, and replan cancellation (~130 new tests; suite now
  311 tests in ~6 s)
- `tests/conftest.py` with a shared mocked-Overpass fixture, and pytest
  configuration centralized in `[tool.pytest.ini_options]` so a plain
  `pytest` runs with the same coverage flags locally and in CI

## [1.2.1] — 2026-07-15

### Security

- Viewer no longer leaks exception detail in HTTP 500 responses (the `upload_gpx`
  and `create_wormhole` handlers now return a generic message and log the real
  error server-side)
- SocketIO CORS now defaults to same-origin instead of a hardcoded `*`;
  `MAP_DATA_CORS_ORIGINS` opts into a specific origin list
- Optional access-token gate via `MAP_DATA_ACCESS_TOKEN` (off by default) for
  network deployments; documented the `--host 0.0.0.0` attack surface in the
  viewer docs

### Fixed

- Guarded three latent `None`-dereference paths surfaced by mypy: `buffer_line`
  raises a clear error for a way with no geometry; `osm_cloud` raises a clear error
  if the UTM-to-local transform is still unresolved at startup (rclpy shutdown race)
  instead of crashing later; `upload_gpx` rejects a file part with no filename
  (HTTP 400) instead of raising `TypeError`
- Fixed `TrackerNode.num_waypoints` never being updated in the ROS node
- Fixed polygon rasterization re-blocking holes when drawing obstacles
- Fixed inconsistent UTM zone forcing during map parsing
- Fixed `combine_ways` crash when OSM relation merging yields disconnected MultiLineString geometries
- Fixed `Way.to_pcd_points` ignoring the `density` parameter for linestring geometries
- Fixed `Way.to_pcd_points` cache returning stale results when called with different arguments
- Fixed `parse_gpx_file` / `parse_yaml_file` returning inconsistent shapes on empty input
- Fixed `parse_gpx_file` only reading waypoints — now falls back to tracks and routes
- Fixed RRT* `__main__` demo crashing due to tuple start/goal (requires `np.array`)
- Synced hardcoded fallback `sand` surface cost (`0.7` → `0.4`) with `planner_defaults.yaml`
- Wired up the dead `mapdata_path` launch argument in `osm_cloud.launch.py` (bare
  `mapdata_file`/`gpx_file` names now resolve against the data directory)

### Changed

- Overpass `run_queries` now filters server-side by the tag families the parser
  inspects instead of downloading every way/node in the bounding box; matching
  multipolygon relations and their member ways are recursed in so those obstacles
  are still classified
- Removed the no-op `joblib` threading parallelism from `ReplanPath.replan` (the
  A*/RRT* segment work is GIL-bound); segments run sequentially and the grid cache
  is warmed once up front, removing a redundant per-segment cache-build race
- Removed the now-unused `joblib` runtime dependency from `pyproject.toml`
- Deduplicated the triplicated way-resolution pipeline in `viewer/routes.py` into a
  shared `_resolve_way` helper, and documented the `MapData` shallow-vs-deep copy
  invariant
- Removed the unused multi-robot `robot_id` scaffolding from the tracker (parameter,
  telemetry field, and `helhest.yaml` entry) — the viewer targets a single robot

### Added

- Static type checking with `mypy` (`[tool.mypy]` in `pyproject.toml`), enforced
  in CI (`typecheck` job) and as a pre-commit hook, to catch bugs like
  keyword-only-argument mismatches and inconsistent Flask route return types
- Interactive viewer: `GET /api/export/geojson` endpoint and toolbar button to download the merged (annotation-resolved) map as a `.geojson` file, for use in QGIS/geojson.io
- Unit tests for `osm_cloud` pure helper functions (`create_grid`, `points_near_ref`, `transform_points`, `split_ways_to_points`)
- `pytest-cov` coverage reporting in CI
- `.pre-commit-config.yaml` for local ruff lint/format checks
- Documented the `map_data_info` CLI (including `--validate`), the viewer's `--data-dir`/`--host`/`--port` flags, and the `THUNDERFOREST_API_KEY`/`SEZNAM_API_KEY` environment variables in the README and viewer docs
- Unit test for the `osm_cloud` ROS node initialization (parameter wiring, publishers, timer)
- Tests for `parse_osm_rels` multipolygon member-way tagging, `combine_ways` disconnected members, `Way.to_pcd_points` cache invalidation, empty-GPX return shape, the off-path zero-cost regression, and launch-argument consumption
- NumPy-style docstrings for `pathsolver/grid_constructor.py`, `viewer/helpers.py`, and the `viewer/routes.py` handlers

## [1.2.0] — 2026-07-14

### Fixed

- Fixed critical positional argument crash in `osm_cloud.py`'s `run_all`
- Fixed custom planner costs being silently ignored by the viewer and path planner
- Fixed application crash when refreshing OSM data over a loaded `.mapdata` file
- Fixed GPX launch mode being unreachable in `osm_cloud.launch.py`
- Fixed phantom zero-cost cells appearing off-path due to spacing mismatches
- Fixed non-atomic annotation saves and missing locks causing corruption
- Fixed `__version__` single-sourcing (now reads dynamically via `importlib.metadata`)
- Fixed double-normalization in quadratic neighbor cost logic
- Fixed viewer routes re-raising HTTP exceptions properly and applying zero-coordinate checks

## [1.1.0] — 2026-07-07

### Added

- Interactive viewer: base-layer switcher with a satellite imagery option (Esri World Imagery); the selection persists across sessions
- Interactive viewer: copy-to-clipboard buttons for lat/lon in the node inspector
- Interactive viewer: per-annotation "revert geometry" action (↺ in the Annotations panel) to undo geometry drags back to the last loaded state
- Interactive viewer: the planner distance readout now labels whether it shows straight-line waypoint distance or actual planned path length
- `map_data_viewer --telemetry-rate` flag to configure the Tracker telemetry broadcast rate (default 2 Hz)
- `map_data_info --validate` checks a `.mapdata` file for structural issues (missing metadata or geometry, duplicate way IDs, nodes missing from the cache, disconnected footway networks) and exits non-zero when any are found

### Changed

- The package now targets ROS2 Jazzy or later and Python 3.12+
- `create_mapdata` no longer requires ROS2 — it falls back to the repo data directory when `ament_index_python` is unavailable
- Packaging metadata (version, dependencies) is single-sourced in `pyproject.toml`; `requirements.txt` was replaced by the `[dev]` extra
- CI runs ruff lint/format checks and tests on Python 3.12 and 3.13

### Fixed

- `astar_search` used syntax unavailable on the previously documented minimum Python version
- Stale version numbers in `setup.py` and the Overpass User-Agent

## [1.0.0] — 2026-05-29

### Added

- Interactive viewer: way splitting, node deletion, and node position drag editing
- Interactive viewer: nodes can be inserted into OSM ways by dragging the blue midpoint handles between existing nodes in Edit mode
- Interactive viewer: barrier ways can now be split (✂️ button on nodes), matching the existing road and footway split behaviour; closed barriers are excluded
- Interactive viewer: vertex-level editing for manual annotations in Edit mode
- Interactive viewer: tag editing with save and undo support
- Interactive viewer: audit change log stored in `.annotations.json`
- Interactive viewer: feature search by ID or name in the sidebar; search now also matches all OSM tag values and, for annotations, the annotation type and all extra property keys and values (e.g. searching "wall" or "barrier" finds matching annotations)
- Interactive viewer: category and subtype visibility toggles
- Interactive viewer: Leaflet.Snap integration for precise annotation alignment
- Interactive viewer: GPX file import for waypoint overlays
- Interactive viewer: GPX upload modal with map name input (previously a stub)
- Interactive viewer: drag-and-drop `.mapdata` file upload; `/api/upload_mapdata` validates via `MapData.load` and saves to the data directory with collision-safe naming
- Interactive viewer: Tracker mode for live robot position via ROS2
- Interactive viewer: planner mode can download and parse OSM data on demand
- Interactive viewer: planning parameters (`grid_margin`, `obstacle_radius`, `buffer_widths`, `grid_cost_weight`) configurable in all three map creation dialogs (fetch area, GPX upload, planner fetch) via collapsible advanced-options panels; server defaults populate fields on load
- Path planning module (`pathsolver`) with A* graph search and cost-grid support
- Path planning: annotated paths take priority over obstacle cells
- Path planning: paths-only planning mode (constrained to mapped ways)
- Path planning: cancellable planning requests
- New planner config parameters in `planner_defaults.yaml`: `grid_cost_weight`, `obstacle_radius`, and per-type `buffer_widths` (`road`, `footway`, `barrier`) — previously hardcoded in source
- OSM response caching: Overpass query results are persisted to a `.osm_cache.json` sidecar file and reused on subsequent loads when the bounding box matches, avoiding redundant network requests
- YAML waypoint format as an alternative to GPX
- `map_data_info` CLI tool to print statistics about a `.mapdata` file
- `osm_cloud` launch file with configurable grid topic and static transform publishing
- `osm_cloud`: dynamic reconfigure support for runtime tuning of `max_path_dist`, `neighbor_cost`, and `grid_res`
- Documentation site (MkDocs Material)
- Dedicated `Testing` documentation page (`docs/dev/testing.md`) with per-module design notes and guidance for adding new tests
- `pyproject.toml` with ruff configuration for code style enforcement, compatible with ROS2 builds
- Type hints across core and utility modules
- pytest suite covering core logic and path planning edge cases
- Expanded test suite: `test_overpass.py` (retry logic, rate limiting, status polling), `test_errors.py` (malformed GPX, corrupt files, Overpass timeouts, planning failures), `test_parsing.py` (OSM element classification and buffering), `test_fill_grid.py` (footway cost assignment, barrier cell marking), `test_viewer_helpers.py` (GeoJSON roundtrip, way splitting, change log migration), `test_viewer_routes.py` (annotation CRUD, path-traversal security, way operations), and extended `test_integration.py` (OSM cache roundtrip, bbox mismatch, `parse_intersections`)

### Changed

- Interactive viewer: GPX download now exports a `<trk><trkseg><trkpt>` track by default; a Track / Waypoints toggle in the planner panel switches back to the legacy `<wpt>` format
- Interactive viewer: annotation vertex handles in Edit mode now only appear when the annotation is clicked, not for all annotations at once
- Interactive viewer: annotation vertex handles now use the same orange circle + midpoint style as OSM node editing, replacing Leaflet.draw square handles
- Interactive viewer: transparent overlay markers provide larger click/drag hit targets for OSM nodes, annotation vertices, and planner waypoints without changing their visual appearance
- Interactive viewer: node drag in Edit mode is more responsive
- `visualize_mapdata` CLI tool removed; the browser-based viewer supersedes it
- `grid_cost_weight`, `obstacle_radius`, and `buffer_widths` are now per-run arguments to `grid_astar`, `RRTStar`, and `ReplanPath`; `osm_margin + reserve_margin` replaced with a single `grid_margin` constant (150 m default) accepted as a per-call override in `MapData.__init__`, `parse_osm_nodes`, and `separate_ways`
- `MapData.get_points()` now vectorizes UTM conversion by passing full lat/lon arrays to `utm.from_latlon` in one call instead of looping per node; all nodes are projected into the map's zone for consistency
- `RRTStar` now supports Informed RRT* sampling (`informed=True`, default): once an initial path is found, random samples are drawn from an ellipsoidal subset defined by the current best cost, accelerating convergence toward the optimum
- `RRTStar` now supports adaptive neighbor radius (`adaptive_radius=True`, default): the rewiring radius shrinks as `γ·√(log n / n)` so the number of rewiring checks stays bounded while preserving asymptotic optimality
- `smooth_path` now returns the best collision-free intermediate state instead of reverting to the original path entirely when a smoothed segment collides with an obstacle
- `ReplanPath` refactored into focused sub-modules: grid construction moved to `PathGrid` (`pathsolver/grid_constructor.py`), path smoothing to `smooth_path` (`pathsolver/smoothing.py`), and matplotlib debug visualization to `visualize_replan` (`pathsolver/visualizer.py`)
- Core architecture split into modular components: `OverpassClient`, `parsing`, `serialization`
- Config loading centralized to `map_data/utils/config.py`, eliminating duplicated YAML-loading logic from `map_data.py` and `replan.py`
- Logging configuration centralized in `setup_logging()` (`map_data/utils/config.py`); `info.py`, `create_mapdata.py`, and `viewer/app.py` now call it inside `main()` instead of invoking `logging.basicConfig` at module level with inconsistent formats
- `.mapdata` serialisation migrated from pickle to JSON + WKT; legacy pickle support was subsequently removed for security reasons
- Overpass queries parallelised for faster map data loading
- `Way` class refactored to a `@dataclass` with full type hints
- `os.path` replaced with `pathlib.Path` throughout the codebase
- Code formatting standardized via ruff across all source modules
- `pyproject.toml` and `setup.py` aligned for ROS2 build compatibility

### Fixed

- `visualizer.py`: swapped X/Y axis labels corrected — Easting is now on the X axis, Northing on Y
- Interactive viewer: node drag in Edit mode missed clicks intermittently because canvas node markers rendered below the SVG ghost layer; node markers now use the SVG renderer so events reach them directly
- Interactive viewer: adding a node to a buffered (Polygon) way drew a faint spike from the buffer outline back to the new node position because `apply_added_nodes` inserted the centerline coordinate into the exterior ring of the buffer polygon; geometry is now left unchanged for Polygon ways and only `way.nodes` is updated
- Interactive viewer: split segments of buffered footways and barriers were rendered thinner than the original after a node had been added to the way; the spike inserted into the buffer polygon corrupted its area/perimeter, causing `split_way` to calculate a smaller-than-correct buffer radius
- Interactive viewer: splitting a way at a synthetic (user-added) node failed silently because `apply_added_nodes` was not called before `split_way` in the segments and node-list endpoints; synthetic nodes are now inserted into the way geometry and an extended nodes cache is built so the split resolves correctly
- Interactive viewer: added nodes did not appear anywhere in the sidebar; the `add_node` event is now written to the change log on creation and removed on undo, and added-node entries are shown in the Annotations panel with an undo button
- Interactive viewer: deleting one segment of a split way caused the entire original way to disappear on the next file reload; segment deletions are now stored under their virtual ID (`"<id>:<index>"`) so only the deleted segment is suppressed while the remaining segments survive
- Interactive viewer: reverting any annotation edit (tag override, node deletion, node move) on a way that had also been split left the stale pre-revert geometry on the map alongside the newly restored geometry until page reload; `_reloadWay` now always uses the segments endpoint so split virtual layers (`id:n`) are atomically replaced
- Interactive viewer: Closed roads and footways (e.g. roundabouts) were rendered as filled polygons instead of an annular ring: `buffer_line` now converts a closed-loop `Polygon` to a `LineString` before buffering, unless the way carries `area=yes`
- Interactive viewer: tag change-log entries silently disappeared from the changes panel after any metadata refresh (`refreshMetadata` / `loadMapData`) because `tagMap` used numeric keys while the server's `change_log` stores tag ids as strings; both call-sites now normalise to string keys
- Interactive viewer: `_reselectFeature` and `focusFeatureById` now compare `String(_featureId) === String(wayId)`; previously strict equality failed to reselect real OSM ways (numeric `_featureId`) after a reload that converted the ID to a string, leaving the feature visually deselected
- Interactive viewer: duplicate `click` listeners on `way-edit-save` and `way-edit-add-prop-btn` caused double row insertion and double API calls on each action
- Interactive viewer: planner `mousemove`/`mouseup` handlers accumulated on the map with each `redraw()` call; handlers are now tracked in `_mapDragListeners` and removed via `map.off()` before each redraw
- Interactive viewer: `fetch_area` and OSM data parsing now run in a background thread; the route returns a task ID immediately and the client polls `/api/fetch_area/<task_id>` for completion, preventing UI hangs and WebSocket timeouts during long Overpass fetches
- Annotation deletion via the Del key in the viewer
- Path traversal vulnerability in viewer API: user-supplied `file` parameter is now validated against the resolved data directory before any file access
- `/api/fetch_area` now rejects requests where `min_lat >= max_lat` or `min_lon >= max_lon`
- `parse_yaml_file` now wraps all parse errors in a try/except and returns `[]` with a log message, matching the error contract of `parse_gpx_file`
- Path planning with split ways
- Thread-safe cancellation in the replanning module
- `create_mapdata` node: existing file load was missing the `.mapdata` suffix, causing `MapData.load` to receive an incorrect path
- `create_mapdata` node: `--download` flag was passed as a positional argument to `process_map_data`, now correctly passed as a keyword argument
- Multi-zone UTM boundary warning when loaded area spans two UTM zones

- `route_planner` preloads its map and caches one `GraphPlanner` per map / way set / snap distance (`plan_route(planner=...)`); a request plans in milliseconds instead of rebuilding the graph.

- Planner screen: Robotour goal QR codes per waypoint (`/api/qr`, `map_data.utils.qr`) shown full screen for the robot camera or downloaded as PNG.

- Goal QR codes are vector art (`/api/qr.svg`, `qr_svg`): the caption used to be rasterised into the PNG, so it went blocky when the viewer scaled the code up to fill the screen. The modal now shows an SVG with the caption as HTML text beside it, and offers an SVG download for printing.
