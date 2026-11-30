# Planner

The **Planner** mode lets you design robot missions and compute planned paths directly in the
browser, using the same algorithms as the `map_data_plan` [CLI tool](planning.md).

## Workflow

1. Load a `.mapdata` file, then switch to **PLANNER** using the tab in the top-right corner (the
   tab stays grayed out until a map is loaded).
2. Click on the map to place waypoints: the start is a blue **S**, the goal an orange **G**, the
   ones between are small white dots. Drag any waypoint to adjust it. With **Start at
   robot** ticked the first waypoint is the robot itself, so you only click the goals.
3. Select a planning mode and configure parameters in the sidebar.
4. Click **Replan Path** to compute the path between the placed waypoints. Click it again
   while it is planning to cancel.
    - If planning fails, the reason shows under the button in plain words (for example "Goal
      is outside the loaded map"; see [failure reasons](planning.md#action-failure-reasons)).
    - A planned route replaces the waypoints. Use **Keep Endpoints** to go back to start and
      goal.
    - Right-click a waypoint to delete it or show its
      [QR code](planning.md#goal-qr-codes-planner-screen).
5. Download the result as a GPX file or hand it to another device via **Wormhole**.

## Sidebar controls

### Import and export

| Button | Description |
|--------|-------------|
| **Import GPX** | Load an existing GPX track as the initial set of waypoints |
| **Download** | Export the planned path as a `.gpx` file |
| **Wormhole** | Send the waypoints (the planned path after Replan) as GPX over [magic-wormhole](https://magic-wormhole.readthedocs.io/); see below |
| **GPX: Track / Waypoints** | Format for Download and Wormhole: one `<trk>` track or separate `<wpt>` points |
| **Delete All** | Remove all placed waypoints |
| **Keep Endpoints** | Remove intermediate waypoints, keeping only start and end |
| **Start at robot** | Pin the first waypoint to the robot's live position and plan from there |
| **QR goal** | Full-screen QR code of the last waypoint; see [Goal QR codes](planning.md#goal-qr-codes-planner-screen) |

For a **Wormhole** transfer, the viewer shows a code, and the receiving device runs
`wormhole receive <code>`. The viewer host needs the `wormhole` CLI on its `PATH`
(`pip install magic-wormhole`). Closing the dialog cancels the transfer.

!!! info "Start at robot"
    The toggle stays disabled until the tracker reports a robot position. Telemetry arrives
    in all modes, so the Robot layer does not need to be active. While the toggle is enabled,
    waypoint 0 follows the robot and **Replan Path** refreshes it before planning.

### Planning mode

| Mode | Description |
|------|-------------|
| **All terrain — A\*** | Grid-based A\* that finds the optimal path while avoiding OpenStreetMap (OSM) barriers and manual annotations. Recommended for most off-road scenarios. |
| **All terrain — RRT\*** | Sampling-based rapidly-exploring random tree (RRT\*) planner. Suited for large open areas; falls back to Grid A\* if no path is found within the iteration budget. |
| **Paths only** | Constrains the route to the OSM road and footway network, including manually annotated paths. Produces on-network routes. |

!!! info "Path priority"
    OSM ways and annotated paths take **priority over obstacles**. A path overlapping a
    barrier polygon is treated as traversable, allowing you to route through obstacles
    (such as a gate in a fence).

### Routing options

- **Plan on Footways** — include pedestrian footways as traversable ways (default: enabled).
- **Plan on Roads** — include vehicle roads as traversable ways.

### Planner parameters

Parameter defaults come from `config/planner_defaults.yaml`, with one exception. When the
viewer runs under ROS 2 and the tracker's `planner_node` parameter is active (default:
`/route_planner`), Cell Size, Obstacle Inflation, Simplify Path and Smooth Path are taken from
the node's current parameters. The UI then displays "defaults from /route_planner".

These four fall back to `config/planner_defaults.yaml` when there is no ROS 2, when
`planner_node` is `""`, or when the node does not answer within 0.5 s.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Cell Size (m) | `0.25` | Grid resolution for all-terrain planning |
| Obstacle Inflation (m) | `0.25` | Margin added around barrier polygons |
| Simplify Path | on | Drop vertices whose shortcut stays collision-free (Douglas-Peucker) |
| Smooth Path | off | Apply gradient-descent smoothing to the planned path |
| Grid Cost Weight | `5.0` | How strongly the cell cost weighs against path length in all-terrain planning |
| Show Cost Grid | off | Overlay the traversal cost grid of the current view on the map for debugging: path cells from purple (low cost) to green (high), see the legend; black = obstacle, grey = off path |

### Highway costs

The **Highway Costs** button opens a configuration dialog where you can assign base traversal
costs (0.0 = preferred, 1.0 = costly) to each OSM highway type and additional penalties per
surface material. Both **Paths only** (graph planner) and **All terrain** (grid planner) use
these costs. The graph planner weights its edge costs by the way costs.

**Save** keeps the costs for this browser tab only and writes nothing to
`config/planner_defaults.yaml`. **Reset** restores the defaults.

### Traversability rules

The **Traversability Rules** button opens the traversability rule file
(`config/traversability.yaml`) in an editor.
See [Traversability rules](planning.md#traversability-rules) for rule syntax and synchronization requirements with other nodes.

- **Apply** checks the rules and uses them for planning and the cost-grid overlay in the current
  browser tab. A way the rules refuse is handled per planning mode:
    - **Paths only** never routes over it.
    - **All terrain** treats it as open ground (off-path cost).
- **Save to file** writes the edited rules to disk. `route_planner` picks up the saved file on its next goal. `osm_cloud` reads the file only at startup, so it needs a restart.
- **Reload from file** discards unsaved edits and reloads the file from disk.
- **Show only plannable ways** hides ways that **Paths only** will not route over (refused by rules, stairs, or unselected way types).
