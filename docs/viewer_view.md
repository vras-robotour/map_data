# Viewer

The **Viewer** mode is the default mode of the interactive viewer. It lets you inspect
and edit parsed map features, manage layer visibility, and draw manual annotations.

## Toolbar

| Tool | Shortcut | Action |
|------|:--------:|--------|
| **VIEW** | `v` | Inspect map features. Click any object to view its OpenStreetMap (OSM) tags and properties in the sidebar |
| **EDIT** | `e` | Select and edit existing ways, nodes, and custom annotations |
| **+ OBS** | `a` | Draw rectangles, polygons, or circles to add manual obstacle annotations |
| **+ PATH** | `p` | Draw custom paths or footways as line annotations. Intersections with other ways form crossroads |
| **DEL** | `d` | Remove objects and custom annotations by clicking on them |
| **FETCH** | `f` | Draw a bounding box to download and parse a new OSM area (up to 25 km² including the grid margin) |
| **GPX** | `g` | Upload a `.gpx` file to create a new map from a GPS track |
| **CLEAR** | | Clear currently loaded map data |

### Keyboard shortcuts

Keyboard shortcuts work while you are not typing into an input field or modal. Mutating
actions are disabled in the read-only demo.

| Key | Action |
|-----|--------|
| `v` | Switch to the **VIEW** tool |
| `e` | Switch to the **EDIT** tool |
| `a` | Switch to the **+ OBS** tool (add obstacle annotation) |
| `p` | Switch to the **+ PATH** tool (add path annotation) |
| `d` | Switch to the **DEL** tool |
| `f` | Switch to the **FETCH** tool (fetch OSM area) |
| `g` | Open GPX file picker |
| `n` | Toggle display of way vertices (**VIEW** tool) |
| `h` | Hide or unhide currently selected way (**VIEW** tool) |
| `Escape` | Deselect current selection, or return to the **VIEW** tool |
| `Delete` / `Backspace` | Delete selected annotation (**EDIT** tool), or selected node/way (**VIEW** tool) |
| `Ctrl+Z` / `Cmd+Z` | Undo last change |
| `Ctrl+Shift+Z` / `Ctrl+Y` / `Cmd+Shift+Z` | Redo last undone change |

## Editing ways and annotations

With **EDIT** active:

- Click a road, footway or barrier to load its nodes. Drag a node to move it, drag a midpoint
  handle to insert a node, or drag the way's body to move the whole way.
- Press on an annotation to select it, then drag to move it. Its vertex and midpoint handles
  move and insert vertices, as they do for ways.

With **VIEW** active, right-click opens a context menu:

| Target | Entries |
|--------|---------|
| Way | **Show / Hide Nodes**, **Edit Properties** (edit its tags), **Hide Object** (or **Show Object**), **Delete Object** |
| Node (shown with **Show Nodes** or `n`) | **Split Way** (interior nodes of roads, footways and open barriers), **Delete Node** |
| Annotation | **Edit Properties**, **Delete Annotation** |

Drawing a new obstacle or path opens the **New Annotation** dialog. It asks for:

- the type;
- a barrier type (obstacle), or a highway type and width (path);
- any extra properties.

While drawing with **+ PATH**, the cursor snaps to existing roads, footways, barriers and
annotations.

## Layers panel

The sidebar **Layers** panel toggles visibility for each feature category:

| Layer | Color | Description |
|-------|-------|-------------|
| Roads | Dark grey | Vehicle roads from OSM |
| Footways | Yellow | Pedestrian paths |
| Barriers | Red | Untraversable features (walls, buildings, fences, water) |
| Crossroads | Purple | Detected footway intersection points |
| Annotations | Orange | Manually drawn obstacles and paths |
| Waypoints | Blue | GPX waypoints from the loaded track |
| Robot | Green | Live robot position (visible when ROS 2 is available) |

A search box at the top filters the map to ways whose ID or tag values (such as the name) match,
and annotations whose ID, type or properties match. Roads, Footways and Barriers expand into one
checkbox per `highway` / `barrier` value, with feature counts.

The layer control in the bottom-left corner of the map switches the base layer between standard
**OpenStreetMap** tiles and **Satellite** imagery (Esri World Imagery). The choice is
remembered in the browser.

## Properties panel

With **VIEW** active, clicking any feature opens its properties in the sidebar, displaying
its OSM tags, category, and geometry. When inspecting individual nodes, copy buttons next
to latitude and longitude copy coordinates to the clipboard.

## Annotation panels

Three collapsible panels track manual edits:

- **Annotations** — list of drawn obstacles and paths. Revert buttons restore individual geometries.
- **Changes** — features modified since load (tag edits, node moves, splits, additions, deletions). Each entry supports revert. `Ctrl+Z` / `Ctrl+Shift+Z` undo and redo edits sequentially.
- **Hidden** — features hidden from the map via the context menu or `h` key.

Incremental edits are automatically saved to the annotation store (`<stem>.annotations.json`)
in the data directory.

### Exporting edited map data

- **Export button:** Downloads the fully merged map as `<stem>.exported.mapdata`, with all annotations, node moves, splits, and deletions applied. It does not overwrite the source `.mapdata` file on disk.
- **GeoJSON button:** Downloads the merged map as a `.geojson` file for inspection in geographic information system (GIS) tools such as QGIS.

---

## Programmatic annotations

`map_data.edits.annotation_store` opens a store for editing and writes it back atomically. See [Data formats](dev/data_formats.md#annotationsjson-sidecar-format) for the schema.

Do not edit a map from a script while the viewer is editing it, because the store's lock is per process.

```python
import uuid

from map_data.annotations import annotation_path_for
from map_data.edits import annotation_store

with annotation_store(str(annotation_path_for("coords.mapdata"))) as store:
    store.setdefault("annotations", []).append(
        {
            "id": str(uuid.uuid4()),
            "type": "obstacle",
            # WGS-84 [lon, lat]
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [[14.5678, 50.1234], [14.5680, 50.1234], [14.5680, 50.1236], [14.5678, 50.1234]]
                ],
            },
            "properties": {},
        }
    )
```

The viewer, `map_data_plan`, `route_planner` and `osm_cloud` merge the store when they load the map.
