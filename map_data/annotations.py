"""
Apply a viewer annotation store to a `MapData`.

The viewer keeps every user edit of a map (deleted ways/nodes, splits, moved
nodes, tag overrides, drawn paths and obstacles) in ``<stem>.annotations.json``
next to the ``.mapdata`` file. Merging it here, outside the web app, lets
scripts, ``map_data_plan`` and the ROS nodes use the map the viewer shows.
`load_mapdata_with_annotations` is the one-call entry point and
`apply_store` the merge itself.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import shapely
import utm
from shapely import STRtree
from shapely.geometry import Point

from map_data.edits import (
    AnnotationStoreError,
    apply_added_nodes,
    apply_node_position_overrides,
    edited_nodes_cache,
    geojson_geom_to_utm,
    get_deleted_way_ids,
    get_detached_node_ids,
    get_node_position_overrides,
    get_split_node_ids,
    load_annotations,
    rebuild_way_without_nodes,
    split_way,
)
from map_data.map_data import MapData
from map_data.traversability import TraversabilityRules, load_traversability
from map_data.utils.serialization import load_mapdata
from map_data.utils.way import NON_ROUTABLE_HIGHWAY_VALUES, Way

logger = logging.getLogger(__name__)

_CAT_FOR_LIST = {
    "roads_list": "road",
    "footways_list": "footway",
    "barriers_list": "barrier",
}

#: Default width (m) of an annotated path without a ``width`` property.
DEFAULT_ANNOTATION_WIDTH_M = 1.5
#: Ways that moved a shared node to within this many degrees (~0.5 m) of each other keep sharing it.
SAME_SPOT_DEG = 5e-6
#: An end of a drawn path, or a moved end of any way, this close (m) to another way is
#: joined to it (`join_ways`); the viewer does not snap, so this is the aim needed.
JOIN_DISTANCE_M = 5.0
#: The junction is an existing node of that way when one is this close (m) to the nearest
#: point, else a new node on the edge.
JOIN_NODE_M = 1.0
#: Pass as ``annotations_path`` to load the map without any annotation store.
NO_ANNOTATIONS = "none"


def _same_spot(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return abs(a[0] - b[0]) < SAME_SPOT_DEG and abs(a[1] - b[1]) < SAME_SPOT_DEG


def annotation_path_for(mapdata_path: str | Path) -> Path:
    """``<dir>/<stem>.annotations.json`` for a ``.mapdata`` file."""
    p = Path(mapdata_path)
    return p.with_name(f"{p.stem}.annotations.json")


def load_summary(
    path: str | Path,
    md: MapData,
    store: dict[str, Any],
    annotations: str | None,
    exclude_highway: Iterable[str],
    trav_path: Path | None,
    *,
    crossroads: bool = False,
) -> str:
    """
    One-line "loaded <map>: ..." summary of a loaded map.

    *annotations* is the store argument used when loading (``None`` for the
    default sidecar), *trav_path* the resolved traversability rule file.
    """
    if annotations == NO_ANNOTATIONS:
        store_name = "none"
    else:
        ann_path = Path(annotations).expanduser() if annotations else annotation_path_for(path)
        store_name = ann_path.name if ann_path.is_file() else "no store"
    removed = getattr(md, "traversability_removed", {})
    junctions = f"{len(md.crossroads_list)} crossroads; " if crossroads else ""
    return (
        f"loaded {Path(path).name}: {len(md.footways_list)} footways, "
        f"{len(md.roads_list)} roads, {junctions}"
        f"annotations={store_name} ({len(store.get('deleted_ways', []))} deleted ways, "
        f"{len(store.get('annotations', []))} drawn), "
        f"excluded highway={','.join(exclude_highway) or 'none'}, "
        f"traversability={trav_path.name if trav_path else 'none'} ("
        + (", ".join(f"{reason} {count}" for reason, count in removed.items()) or "nothing removed")
        + ")"
    )


def apply_way_edits(md: MapData, store: dict[str, Any], *, recompute: bool = True) -> bool:
    """
    Apply way/node deletions, splits and node position overrides to *md*.

    Returns whether the crossroads are stale; with ``recompute=False`` the caller
    must `recompute_crossroads` then (once, after
    all its passes).

    Reassigns ``roads_list``/``footways_list``/``barriers_list`` (and
    ``crossroads_list`` when a way list changed); individual ``Way`` objects
    of the input lists are never mutated, so this is safe on a shallow copy.

    ``md.nodes_cache`` is replaced (not mutated) by one that also holds added
    nodes, detached split ends and moved positions, since the graph planner
    takes node positions from it.
    """
    zn, zl = md.zone_number, md.zone_letter
    # Without the moves: they are per way, so the second pass places them, and the
    # first one must not rebuild a way from a position another way moved its node to.
    nodes_cache = md.nodes_cache = edited_nodes_cache(
        {**store, "node_position_overrides": {}}, md.nodes_cache
    )

    stale = False
    deleted_way_ids = get_deleted_way_ids(store)
    has_node_dels = bool(store.get("deleted_nodes"))
    has_splits = bool(store.get("split_ways"))
    has_added_nodes = bool(store.get("added_nodes"))

    if deleted_way_ids or has_node_dels or has_splits or has_added_nodes:
        # Grouped by way once: scanning the store's lists per way is O(ways x entries).
        del_by_way: dict[int | str, set[int]] = {}
        for d in store.get("deleted_nodes", []):
            del_by_way.setdefault(d["way_id"], set()).add(d["node_id"])
        added_by_way: dict[int, list[dict[str, Any]]] = {}
        for a in store.get("added_nodes", []):
            added_by_way.setdefault(a.get("way_id"), []).append(a)
        for lst_name in ("roads_list", "footways_list", "barriers_list"):
            cat = _CAT_FOR_LIST[lst_name]
            new_lst = []
            for w in getattr(md, lst_name):
                if w.id in deleted_way_ids:
                    continue
                del_nids = del_by_way.get(w.id)
                if del_nids:
                    w = rebuild_way_without_nodes(w, del_nids, zn, zl, nodes_cache, category=cat)
                    if w is None:
                        continue

                added = added_by_way.get(int(str(w.id).split(":")[0]), [])
                w = apply_added_nodes(w, store, zn, zl, added)

                split_nids = get_split_node_ids(store, w.id)
                if split_nids:
                    segments = split_way(
                        w, split_nids, zn, zl, nodes_cache, get_detached_node_ids(store, w.id)
                    )
                    for i, seg in enumerate(segments):
                        virtual_id = f"{w.id}:{i}"
                        if seg is w:  # split_way declined; don't rename the caller's way
                            seg = copy.copy(seg)
                        seg.id = virtual_id
                        if virtual_id in deleted_way_ids:
                            continue
                        seg_del_nids = del_by_way.get(virtual_id)
                        if seg_del_nids:
                            seg = rebuild_way_without_nodes(
                                seg,
                                seg_del_nids,
                                zn,
                                zl,
                                nodes_cache,
                                category=cat,
                            )  # type: ignore[assignment] # narrowed by the `is None` check below
                            if seg is None:
                                continue
                        new_lst.append(seg)
                else:
                    new_lst.append(w)
            setattr(md, lst_name, new_lst)
        stale = True

    node_pos_store = store.get("node_position_overrides", {})
    if node_pos_store:
        # Moves are recorded per way, node ids are global: a node moved in one way
        # but used by another becomes that way's own copy (fresh negative id), so
        # the planner sees the geometry the viewer draws and the other ways stay put.
        # Segments of one split way share their overrides, hence also the copy.
        lists = ("roads_list", "footways_list", "barriers_list")
        users: dict[int, set[str]] = {}
        for lst_name in lists:
            for w in getattr(md, lst_name):
                for n in w.nodes:
                    users.setdefault(n, set()).add(str(w.id).split(":")[0])
        nodes_cache = md.nodes_cache = dict(nodes_cache)
        next_id = min([0, *nodes_cache]) - 1
        copies: dict[str, dict[int, int]] = {}  # original way id -> {node id: copy id}
        moves: dict[int, dict[str, tuple[float, float]]] = {}  # node id -> {way id: (lat, lon)}
        for wid, way_ov in node_pos_store.items():
            for nid_str, pos in way_ov.items():
                # An override for a node its way does not use (deleted way/node) is stale.
                if wid in users.get(int(nid_str), ()) and int(nid_str) in nodes_cache:
                    moves.setdefault(int(nid_str), {})[wid] = (float(pos["lat"]), float(pos["lon"]))
        for nid, by_way in moves.items():
            spots: list[
                tuple[tuple[float, float], list[str]]
            ] = []  # ways grouped by where they put it
            for wid, pos in by_way.items():
                for spot, wids in spots:
                    if _same_spot(spot, pos):
                        wids.append(wid)
                        break
                else:
                    spots.append((pos, [wid]))
            for (lat, lon), wids in spots:
                if len(spots) == 1 and len(wids) == len(users[nid]):
                    nodes_cache[nid] = {
                        **nodes_cache[nid],
                        "lat": lat,
                        "lon": lon,
                    }  # moved as a whole
                    continue
                nodes_cache[next_id] = {**nodes_cache[nid], "lat": lat, "lon": lon}
                for wid in wids:
                    copies.setdefault(wid, {})[nid] = next_id
                next_id -= 1

        for lst_name in lists:
            new_lst = []
            for w in getattr(md, lst_name):
                ov = get_node_position_overrides(store, w.id)
                if ov:
                    result = apply_node_position_overrides(
                        w,
                        ov,
                        zn,
                        zl,
                        nodes_cache,
                        category=_CAT_FOR_LIST[lst_name],
                    )
                    w = result or w
                    remap = copies.get(str(w.id).split(":")[0])
                    if remap:
                        w = copy.copy(w)
                        w.nodes = [remap.get(n, n) for n in w.nodes]
                new_lst.append(w)
            setattr(md, lst_name, new_lst)
        stale = stale or bool(moves)

    if stale and recompute:
        md.recompute_crossroads()
    return stale


def apply_tag_overrides(md: MapData, store: dict[str, Any], *, recompute: bool = True) -> bool:
    """
    Merge ``store["tag_overrides"]`` into the ways, re-sort roads/footways and
    recompute the crossroads (unless ``recompute=False``, see `apply_way_edits`).
    Returns whether the crossroads are stale.

    Overridden ways are replaced by shallow copies and the way lists are
    reassigned, so this is safe on a shallow copy of the map.
    """
    tag_overrides = store.get("tag_overrides", {})
    if not tag_overrides:
        return False
    for lst_name in ("roads_list", "footways_list", "barriers_list"):
        new_lst = []
        for w in getattr(md, lst_name):
            original_id = str(w.id).split(":")[0]
            ov = tag_overrides.get(original_id)
            if ov:
                w = copy.copy(w)
                w.tags = {**(w.tags or {}), **ov}
            new_lst.append(w)
        setattr(md, lst_name, new_lst)
    new_roads: list[Way] = []
    new_footways: list[Way] = []
    for w in md.roads_list:
        (new_footways if w.is_footway() else new_roads).append(w)
    for w in md.footways_list:
        (new_roads if w.is_road() else new_footways).append(w)
    md.roads_list, md.footways_list = new_roads, new_footways
    if recompute:
        md.recompute_crossroads()
    return True


def apply_way_and_tag_edits(md: MapData, store: dict[str, Any]) -> None:
    """`apply_way_edits` then `apply_tag_overrides`, recomputing the crossroads once."""
    stale = apply_way_edits(md, store, recompute=False)
    stale = apply_tag_overrides(md, store, recompute=False) or stale
    if stale:
        md.recompute_crossroads()


def merge_annotations(md: MapData, store: dict[str, Any], *, recompute: bool = True) -> bool:
    """
    Synthesize a ``Way`` for every drawn annotation in ``store["annotations"]``.

    A ``"path"`` becomes a road or footway (centre line buffered by half its
    ``width``) with synthetic negative node ids in ``md.nodes_cache``; anything
    else becomes a barrier. Adds crossroads where drawn paths meet other ways,
    then runs `join_ways` (*recompute* and the return value are its).
    Mutates *md* in place.
    """
    zn, zl = md.zone_number, md.zone_letter
    # Below the drawn paths an exported map already carries: an id names one way.
    all_ways = md.footways_list + md.roads_list + md.barriers_list
    ann_id = min([0, *(int(str(w.id).split(":")[0]) for w in all_ways)]) - 1
    ann_lines: list[tuple[Way, Any]] = []  # annotated path ways with their centre lines
    drawn_ids: set[int] = set()  # the paths drawn here; a negative id alone is not one
    # Below the synthetic ids apply_way_edits may already have put in the cache.
    node_id = min([0, *md.nodes_cache]) - 1
    for ann in store.get("annotations", []):
        geom = geojson_geom_to_utm(ann["geometry"], zn, zl)
        if geom is None:
            continue
        props = ann.get("properties", {})
        ann_type = ann.get("type", "obstacle")

        w = Way()
        w.id = ann_id
        ann_id -= 1
        w.line = geom

        if ann_type == "path":
            w.tags = {
                "highway": props.get("highway", "path"),
                **({"width": str(props["width"])} if "width" in props else {}),
                **{k: str(v) for k, v in props.items() if k not in ("highway", "width")},
            }
            if geom.geom_type == "LineString":
                width_m = float(props.get("width", DEFAULT_ANNOTATION_WIDTH_M))
                for e_coord, n_coord in geom.coords:
                    lat, lon = utm.to_latlon(e_coord, n_coord, zn, zl)
                    md.nodes_cache[node_id] = {"lat": lat, "lon": lon, "tags": {}}
                    w.nodes.append(node_id)
                    node_id -= 1
                w.line = geom.buffer(width_m / 2)
                w.is_area = True
                ann_lines.append((w, geom))
            (md.roads_list if w.is_road() else md.footways_list).append(w)
            drawn_ids.add(w.id)
        else:
            w.tags = {
                "barrier": props.get("barrier", "wall"),
                **{k: str(v) for k, v in props.items() if k != "barrier"},
            }
            md.barriers_list.append(w)

    # Drawn paths share no node ids with the map, so their crossroads are found
    # geometrically, against centre lines rather than the buffered geometry.
    xy = None
    if ann_lines:
        xy = {n: p.ravel()[:2] for n, p in md.get_points().items()}
        others = [
            (o, md.centre_line(o, xy) or o.line)
            for o in list(md.footways_list) + list(md.roads_list)
        ]
        md.crossroads_list = list(md.crossroads_list) + MapData.geometric_intersections(
            ann_lines, others
        )
    return join_ways(md, store, drawn_ids, xy=xy, recompute=recompute)


def join_ways(
    md: MapData,
    store: dict[str, Any],
    drawn_ids: Collection[int],
    *,
    xy: dict[int, np.ndarray] | None = None,
    recompute: bool = True,
) -> bool:
    """
    Give ways that meet on the map, but share no node id, a node to meet at.

    The graph planner connects ways by node id only, and drawn paths have synthetic
    nodes of their own. Joined here are

    - an unshared end node of a drawn path (a way id in *drawn_ids*; merged relation
      chains have negative ids too, so the sign tells nothing), or one *store* moved,
      to the nearest way within `JOIN_DISTANCE_M`, preferring one of its own
      kind (a footway-only plan never sees the roads);
    - a drawn path and every way its centre line crosses or that ends on it.

    The junction is an existing node of the other way (`JOIN_NODE_M`) or a new
    one on its edge, added to the node lists only, so no geometry moves. Segments of
    one original way are never joined to each other. Changed ways are replaced by
    copies; ``md.nodes_cache`` gains the new nodes in place. *xy* is the nodes'
    ``[easting, northing]`` when the caller has projected them already.

    Returns whether the crossroads are stale, see `apply_way_edits` for
    ``recompute=False``.
    """
    ways = md.footways_list + md.roads_list
    n_foot = len(md.footways_list)
    origin = [str(w.id).split(":")[0] for w in ways]
    drawn = [w.id in drawn_ids for w in ways]
    moved_to = {
        wid: {(float(p["lat"]), float(p["lon"])) for p in way_ov.values()}
        for wid, way_ov in store.get("node_position_overrides", {}).items()
    }
    users: dict[int, set[str]] = {}
    for o, w in zip(origin, ways, strict=True):
        for n in w.nodes:
            users.setdefault(n, set()).add(o)

    def looks_for_a_way(wi: int, n: int) -> bool:
        c = md.nodes_cache.get(n)
        if c is None or len(users[n]) > 1:
            return False
        return drawn[wi] or (c["lat"], c["lon"]) in moved_to.get(origin[wi], ())

    ends = [
        (wi, k)
        for wi, w in enumerate(ways)
        if len(w.nodes) >= 2 and w.nodes[0] != w.nodes[-1]
        for k in (0, -1)
        if looks_for_a_way(wi, w.nodes[k])
    ]
    if not ends and not any(drawn):
        return False

    if xy is None:
        xy = {n: p.ravel()[:2] for n, p in md.get_points().items()}
    owner = []  # every edge of every way as its (way index, edge index)
    for wi, w in enumerate(ways):
        for i in range(len(w.nodes) - 1):
            if w.nodes[i] in xy and w.nodes[i + 1] in xy:
                owner.append((wi, i))
    if not owner:
        return False
    # One vectorised call: a LineString per edge is ~10x slower on a map's ~6000 edges.
    segments = list(
        shapely.linestrings(
            np.array([[xy[ways[wi].nodes[i]], xy[ways[wi].nodes[i + 1]]] for wi, i in owner])
        )
    )
    tree = STRtree(segments)
    inserts: dict[tuple[int, int], list[tuple[float, int]]] = {}  # (way, edge) -> [(along, id)]
    next_id = min([0, *md.nodes_cache]) - 1

    def node_on(j: int, along: float) -> int:
        """The node *along* metres into edge *j*: one of its own when close, else a new one."""
        nonlocal next_id
        vi, i = owner[j]
        if along <= JOIN_NODE_M:
            return ways[vi].nodes[i]
        if segments[j].length - along <= JOIN_NODE_M:
            return ways[vi].nodes[i + 1]
        nid, next_id = next_id, next_id - 1
        e, n = segments[j].interpolate(along).coords[0]
        lat, lon = utm.to_latlon(e, n, md.zone_number, md.zone_letter)
        md.nodes_cache[nid] = {"lat": lat, "lon": lon, "tags": {}}
        inserts.setdefault((vi, i), []).append((along, nid))
        return nid

    joined: list[tuple[int, int, int]] = []  # (way, which end, junction)
    for wi, k in ends:
        end = Point(xy[ways[wi].nodes[k]])
        near = [
            ((owner[j][0] >= n_foot) != (wi >= n_foot), segments[j].distance(end), j)
            for j in tree.query(end.buffer(JOIN_DISTANCE_M), predicate="intersects")
            if origin[owner[j][0]] != origin[wi]
        ]
        if near:
            j = min(near)[2]
            joined.append((wi, k, node_on(j, segments[j].project(end))))

    end_nodes = {ways[wi].nodes[k] for wi, k in ends}  # those are joined above, not as crossings
    for j, (wi, i) in enumerate(owner):
        if not drawn[wi]:
            continue
        for h in tree.query(segments[j], predicate="intersects"):
            vi = owner[h][0]
            if origin[vi] == origin[wi] or (drawn[vi] and h < j):  # a drawn pair comes up twice
                continue
            mine, theirs = ways[wi].nodes[i : i + 2], ways[vi].nodes[owner[h][1] : owner[h][1] + 2]
            if set(mine) & set(theirs):
                continue
            pt = segments[j].intersection(segments[h])
            if pt.geom_type != "Point":  # they run together: not a crossing
                continue
            along = segments[j].project(pt)
            if along <= JOIN_NODE_M and mine[0] in end_nodes:
                continue
            if segments[j].length - along <= JOIN_NODE_M and mine[1] in end_nodes:
                continue
            inserts.setdefault((wi, i), []).append((along, node_on(h, segments[h].project(pt))))

    chains: dict[int, list[int]] = {}  # way index -> its new node list
    # Last edge first, so an insert does not shift the edges still to come.
    for (wi, i), new in sorted(inserts.items(), reverse=True):
        chain = chains.setdefault(wi, list(ways[wi].nodes))
        ids = dict.fromkeys(n for _, n in sorted(new))  # in order along the edge, each once
        chain[i + 1 : i + 1] = [n for n in ids if n not in chain]
    for wi, k, junction in joined:
        chain = chains.setdefault(wi, list(ways[wi].nodes))
        chain.insert(0 if k == 0 else len(chain), junction)
    if not chains:
        return False
    for wi, chain in chains.items():
        ways[wi] = copy.copy(ways[wi])
        ways[wi].nodes = chain
    md.footways_list, md.roads_list = ways[:n_foot], ways[n_foot:]
    if recompute:
        md.recompute_crossroads()
    return True


def apply_store(md: MapData, store: dict[str, Any], *, recompute: bool = True) -> MapData:
    """
    Apply every kind of edit in *store* to a copy of *md* and return it.

    The crossroads are recomputed once, after all passes, when one changed the
    ways; ``recompute=False`` leaves that to the caller, which then must
    `MapData.recompute_crossroads`.

    No pass mutates a ``Way``, a node entry or the waypoints; they rebind the
    map's attributes, except `merge_annotations`, which appends to the way
    lists and adds nodes to ``nodes_cache``. A shallow copy with its own
    containers therefore leaves *md* untouched, far cheaper than a deepcopy.
    """
    md = copy.copy(md)
    md.nodes_cache = dict(md.nodes_cache)
    md.roads_list = list(md.roads_list)
    md.footways_list = list(md.footways_list)
    md.barriers_list = list(md.barriers_list)
    md.crossroads_list = list(md.crossroads_list)
    stale = apply_way_edits(md, store, recompute=False)
    stale = apply_tag_overrides(md, store, recompute=False) or stale
    stale = merge_annotations(md, store, recompute=False) or stale
    if stale and recompute:
        md.recompute_crossroads()
    return md


def load_mapdata_with_annotations(
    mapdata_path: str | Path,
    annotations_path: str | Path | None = None,
    exclude_highway: Iterable[str] = NON_ROUTABLE_HIGHWAY_VALUES,
    traversability: TraversabilityRules | str | Path | None = None,
) -> tuple[MapData, dict[str, Any]]:
    """
    Load a ``.mapdata`` file and merge its annotation store.

    ``annotations_path`` defaults to `annotation_path_for`; a missing
    store yields the unedited map, `NO_ANNOTATIONS` skips it. An unreadable store is
    logged and ignored: the map is returned unedited (no `AnnotationStoreError`).

    ``traversability`` is a
    `TraversabilityRules`, a rule file, or
    ``None`` for the package's ``config/traversability.yaml``. It is applied
    after the store, so tag overrides affect it. ``exclude_highway`` values
    become one leading deny rule. Pass an empty iterable *and*
    ``TraversabilityRules()`` to keep every way.

    Returns ``(map_data, store)``.
    """
    mapdata_path = Path(mapdata_path)
    return edit_mapdata(
        load_mapdata(MapData, mapdata_path),  # not MapData.load: edit_mapdata recomputes once
        mapdata_path,
        annotations_path,
        exclude_highway,
        traversability,
    )


def edit_mapdata(
    md: MapData,
    source_path: str | Path,
    annotations_path: str | Path | None = None,
    exclude_highway: Iterable[str] = NON_ROUTABLE_HIGHWAY_VALUES,
    traversability: TraversabilityRules | str | Path | None = None,
) -> tuple[MapData, dict[str, Any]]:
    """
    Apply the traversability rules and the annotation store to a freshly built *md*.

    `load_mapdata_with_annotations` for a map not read from a ``.mapdata``
    file (see there for the arguments). *source_path* names the default store.
    The crossroads are recomputed once, after the store and the rules.
    """
    source_path = Path(source_path)
    store: dict[str, Any]
    if annotations_path == NO_ANNOTATIONS:
        store = {"version": 1, "annotations": []}
    else:
        ann_path = str(annotations_path or annotation_path_for(source_path))
        try:
            store = load_annotations(ann_path)
        except AnnotationStoreError as e:
            logger.error("Ignoring unreadable annotation store %s", e)
            store = {"version": 1, "annotations": []}
    n_ann = len(store.get("annotations", []))
    if n_ann or store.get("deleted_ways") or store.get("split_ways") or store.get("tag_overrides"):
        logger.info(
            "Applying annotation store to %s (%d drawn annotations)", source_path.name, n_ann
        )
    md = apply_store(md, store, recompute=False)
    # It recomputes the crossroads only when it removes a way.
    if not md.apply_traversability(load_traversability(traversability).extend(exclude_highway)):
        md.recompute_crossroads()
    return md, store
