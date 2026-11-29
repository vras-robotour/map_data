import json
import threading
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import utm
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

from map_data.edits import (
    AnnotationStoreError,
    annotation_store,
    apply_node_position_overrides,
    geojson_geom_to_utm,
    get_deleted_way_ids,
    load_annotations,
    quarantine_annotation_store,
    rebuild_way_without_nodes,
    split_way,
)
from map_data.utils import serialization
from map_data.utils.serialization import atomic_write_json
from map_data.utils.way import Way
from map_data.viewer.helpers import geom_to_geojson, mapdata_to_geojson

# Prague area — UTM zone 33U
_ZN, _ZL = 33, "U"
_E0, _N0 = 458000.0, 5550500.0


def _make_way(id_, nodes, coords):
    return Way(id=id_, nodes=list(nodes), line=LineString(coords), tags={}, in_out="")


# ── GeoJSON conversion ────────────────────────────────────────────────────────


def test_geom_to_geojson_polygon():
    poly = Polygon([(_E0, _N0), (_E0 + 10, _N0), (_E0 + 10, _N0 + 10), (_E0, _N0 + 10), (_E0, _N0)])
    result = geom_to_geojson(poly, _ZN, _ZL)
    assert result["type"] == "Polygon"
    ring = result["coordinates"][0]
    assert all(len(pt) == 2 for pt in ring)
    # [lon, lat] — longitudes near 14°E, latitudes near 50°N
    assert all(13.0 < pt[0] < 16.0 for pt in ring)
    assert all(49.0 < pt[1] < 51.0 for pt in ring)


def test_geom_to_geojson_multipolygon():
    p1 = Polygon([(_E0, _N0), (_E0 + 5, _N0), (_E0 + 5, _N0 + 5), (_E0, _N0 + 5), (_E0, _N0)])
    p2 = Polygon(
        [
            (_E0 + 20, _N0),
            (_E0 + 25, _N0),
            (_E0 + 25, _N0 + 5),
            (_E0 + 20, _N0 + 5),
            (_E0 + 20, _N0),
        ],
    )
    mp = MultiPolygon([p1, p2])
    result = geom_to_geojson(mp, _ZN, _ZL)
    assert result["type"] == "MultiPolygon"
    assert len(result["coordinates"]) == 2


def test_geom_to_geojson_linestring():
    ls = LineString([(_E0, _N0), (_E0 + 50, _N0 + 50)])
    result = geom_to_geojson(ls, _ZN, _ZL)
    assert result["type"] == "LineString"
    assert len(result["coordinates"]) == 2


def test_geom_to_geojson_is_cached_on_geometry_value():
    geom_to_geojson.cache_clear()
    first = geom_to_geojson(LineString([(_E0, _N0), (_E0 + 10, _N0)]), _ZN, _ZL)
    again = geom_to_geojson(
        LineString([(_E0, _N0), (_E0 + 10, _N0)]), _ZN, _ZL
    )  # equal, new object
    moved = geom_to_geojson(LineString([(_E0, _N0), (_E0 + 11, _N0)]), _ZN, _ZL)
    assert again is first
    assert moved != first
    assert geom_to_geojson.cache_info().hits == 1


def test_geojson_geom_to_utm_roundtrip():
    poly = Polygon([(_E0, _N0), (_E0 + 10, _N0), (_E0 + 10, _N0 + 10), (_E0, _N0 + 10), (_E0, _N0)])
    geojson = geom_to_geojson(poly, _ZN, _ZL)
    reconstructed = geojson_geom_to_utm(geojson, _ZN, _ZL)
    assert reconstructed is not None
    assert reconstructed.geom_type == "Polygon"
    assert poly.equals_exact(reconstructed, tolerance=2.0)


# ── Annotation I/O ────────────────────────────────────────────────────────────


def test_load_annotations_missing_file(tmp_path):
    result = load_annotations(str(tmp_path / "nonexistent.json"))
    assert result == {"version": 1, "annotations": []}


def test_save_and_load_annotations_roundtrip(tmp_path):
    path = str(tmp_path / "ann.json")
    store = {
        "version": 1,
        "annotations": [{"id": "abc", "type": "obstacle", "geometry": {}, "properties": {}}],
    }
    with annotation_store(path) as s:
        s.update(store)
    loaded = load_annotations(path)
    assert loaded == store


def test_load_annotations_store_moved_aside_mid_read_is_empty(tmp_path, monkeypatch):
    # A parallel request quarantines the store between the is_file() check and the open.
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    result = load_annotations(str(tmp_path / "gone.json"))
    assert result == {"version": 1, "annotations": []}


def test_quarantine_leaves_a_readable_store_alone(tmp_path):
    path = tmp_path / "ann.json"
    path.write_text('{"version": 1, "annotations": []}')
    assert quarantine_annotation_store(str(path)) is None
    assert path.is_file()


@pytest.mark.parametrize("content", ["{", "[]", "3"])
def test_load_annotations_rejects_an_unreadable_store(tmp_path, content):
    path = tmp_path / "ann.json"
    path.write_text(content)
    with pytest.raises(AnnotationStoreError):
        load_annotations(str(path))


def test_atomic_write_json_writes_through_symlink(tmp_path):
    # colcon symlink-install: install/.../data/x.annotations.json -> src/.../data/x.annotations.json
    target = tmp_path / "src" / "ann.json"
    target.parent.mkdir()
    target.write_text("{}")
    link = tmp_path / "ann.json"
    link.symlink_to(target)
    store = {"version": 1, "annotations": [], "deleted_ways": [{"id": 5}]}
    atomic_write_json(str(link), store, indent=2)
    assert link.is_symlink()
    assert json.loads(target.read_text()) == store


def test_atomic_write_json_keeps_the_file_mode(tmp_path):
    path = tmp_path / "ann.json"
    path.write_text("{}")
    path.chmod(0o644)
    atomic_write_json(path, {"a": 1})
    assert path.stat().st_mode & 0o777 == 0o644


def test_atomic_write_json_new_file_gets_the_umask_default(tmp_path):
    # mkstemp alone would leave 0600.
    atomic_write_json(tmp_path / "new.json", {})
    assert (tmp_path / "new.json").stat().st_mode & 0o777 == 0o666 & ~serialization._UMASK


def test_atomic_write_json_fsyncs_the_file_then_the_directory(tmp_path):
    calls = []
    with (
        patch.object(serialization.os, "fsync", side_effect=lambda fd: calls.append("fsync")),
        patch.object(serialization.os, "replace", side_effect=lambda *a: calls.append("replace")),
    ):
        atomic_write_json(tmp_path / "x.json", {})
    # The second fsync makes the rename itself durable.
    assert calls == ["fsync", "replace", "fsync"]


# ── get_deleted_way_ids ───────────────────────────────────────────────────────


def test_get_deleted_way_ids_dict_format():
    store = {"deleted_ways": [{"id": 5, "category": "barrier", "label": ""}]}
    assert get_deleted_way_ids(store) == {5}


# ── split_way ─────────────────────────────────────────────────────────────────


def test_split_way_linestring_basic():
    coords = [
        (_E0, _N0),
        (_E0 + 25, _N0 + 25),
        (_E0 + 50, _N0 + 50),
        (_E0 + 75, _N0 + 75),
        (_E0 + 100, _N0 + 100),
    ]
    way = Way(id=42, nodes=[1, 2, 3, 4, 5], line=LineString(coords), tags={}, in_out="")
    segments = split_way(way, [3], _ZN, _ZL, None)
    assert len(segments) == 2
    assert segments[0].id == "42:0"
    assert segments[1].id == "42:1"
    seg0_nids = [getattr(n, "id", n) for n in segments[0].nodes]
    seg1_nids = [getattr(n, "id", n) for n in segments[1].nodes]
    assert 1 in seg0_nids
    assert 3 in seg0_nids
    assert 3 in seg1_nids
    assert 5 in seg1_nids


def test_split_way_returns_original_if_no_split_nids():
    way = _make_way(10, [1, 2, 3], [(_E0, _N0), (_E0 + 25, _N0), (_E0 + 50, _N0)])
    result = split_way(way, [], _ZN, _ZL, None)
    assert result == [way]


# ── rebuild_way_without_nodes ─────────────────────────────────────────────────


def test_rebuild_way_without_nodes_basic():
    coords = [(_E0, _N0), (_E0 + 25, _N0 + 25), (_E0 + 50, _N0 + 50), (_E0 + 75, _N0 + 75)]
    way = _make_way(99, [1, 2, 3, 4], coords)
    result = rebuild_way_without_nodes(way, {2}, _ZN, _ZL, None)
    assert result is not None
    result_nids = [getattr(n, "id", n) for n in result.nodes]
    assert 2 not in result_nids
    assert len(result.nodes) == 3


def test_rebuild_way_without_nodes_keeps_a_closed_way_closed():
    coords = [(_E0, _N0), (_E0 + 50, _N0), (_E0 + 50, _N0 + 50), (_E0, _N0 + 50), (_E0, _N0)]
    way = _make_way(8, [1, 2, 3, 4, 1], coords)

    result = rebuild_way_without_nodes(way, {1}, _ZN, _ZL, None)

    assert result.nodes == [2, 3, 4, 2]
    assert result.line.is_closed


def test_rebuild_way_without_nodes_too_few_nodes():
    way = _make_way(7, [1, 2], [(_E0, _N0), (_E0 + 10, _N0 + 10)])
    result = rebuild_way_without_nodes(way, {2}, _ZN, _ZL, None)
    assert result is None


# ── apply_node_position_overrides ─────────────────────────────────────────────


def test_apply_node_position_overrides_linestring():
    p1 = (_E0, _N0)
    p2 = (_E0 + 100, _N0 + 100)
    way = _make_way(55, [1, 2], [p1, p2])

    new_lat, new_lon = utm.to_latlon(_E0 + 50, _N0 + 50, _ZN, _ZL)
    lat1, lon1 = utm.to_latlon(_E0, _N0, _ZN, _ZL)
    lat2, lon2 = utm.to_latlon(_E0 + 100, _N0 + 100, _ZN, _ZL)
    nodes_cache = {
        1: {"lat": lat1, "lon": lon1, "tags": {}},
        2: {"lat": lat2, "lon": lon2, "tags": {}},
    }
    overrides = {1: {"lat": new_lat, "lon": new_lon}}

    result = apply_node_position_overrides(way, overrides, _ZN, _ZL, nodes_cache)
    assert result is not None
    new_coords = list(result.line.coords)
    assert abs(new_coords[0][0] - (_E0 + 50)) < 1.0
    assert abs(new_coords[0][1] - (_N0 + 50)) < 1.0


def test_apply_node_position_overrides_falls_back_to_the_geometry():
    # Node 2 is in neither the overrides nor a nodes cache: its position comes from way.line.
    way = _make_way(56, [1, 2], [(_E0, _N0), (_E0 + 100, _N0 + 100)])
    lat, lon = utm.to_latlon(_E0 + 50, _N0, _ZN, _ZL)

    result = apply_node_position_overrides(way, {1: {"lat": lat, "lon": lon}}, _ZN, _ZL)

    (e1, n1), (e2, n2) = result.line.coords
    assert (e1, n1) == pytest.approx((_E0 + 50, _N0), abs=1e-3)
    assert (e2, n2) == pytest.approx((_E0 + 100, _N0 + 100), abs=1e-3)


def _closed_fence():
    square = [(_E0, _N0), (_E0 + 50, _N0), (_E0 + 50, _N0 + 50), (_E0, _N0 + 50)]
    nodes_cache = {
        nid: dict(zip(("lat", "lon"), utm.to_latlon(e, n, _ZN, _ZL), strict=True), tags={})
        for nid, (e, n) in enumerate(square, 1)
    }
    line = LineString([*square, square[0]]).buffer(1.0)
    way = Way(id=5, nodes=[1, 2, 3, 4, 1], line=line, tags={"barrier": "fence"}, in_out="")
    return way, nodes_cache


def test_apply_node_position_overrides_keeps_a_closed_fence_a_ring():
    way, nodes_cache = _closed_fence()
    lat, lon = utm.to_latlon(_E0 + 55, _N0, _ZN, _ZL)

    result = apply_node_position_overrides(
        way, {2: {"lat": lat, "lon": lon}}, _ZN, _ZL, nodes_cache, category="barrier"
    )

    assert not result.line.covers(Point(_E0 + 25, _N0 + 25))
    assert result.line.covers(Point(_E0 + 55, _N0))


def _multipolygon_building():
    """A building whose courtyard splits it in two (a MultiPolygon), nodes 1-4."""
    square = [(_E0, _N0), (_E0 + 50, _N0), (_E0 + 50, _N0 + 50), (_E0, _N0 + 50)]
    nodes_cache = {
        nid: dict(zip(("lat", "lon"), utm.to_latlon(e, n, _ZN, _ZL), strict=True), tags={})
        for nid, (e, n) in enumerate(square, 1)
    }
    line = Polygon(square).difference(
        Polygon(
            [(_E0 + 20, _N0 - 1), (_E0 + 30, _N0 - 1), (_E0 + 30, _N0 + 51), (_E0 + 20, _N0 + 51)]
        )
    )
    assert line.geom_type == "MultiPolygon"
    way = Way(id=-1, nodes=[1, 2, 3, 4, 1], line=line, tags={"building": "yes"}, in_out="")
    return way, nodes_cache


def test_apply_node_position_overrides_leaves_a_multipolygon_unchanged():
    way, nodes_cache = _multipolygon_building()
    lat, lon = utm.to_latlon(_E0 + 1, _N0 + 1, _ZN, _ZL)

    result = apply_node_position_overrides(
        way, {1: {"lat": lat, "lon": lon}}, _ZN, _ZL, nodes_cache, category="barrier"
    )

    assert result is way


def test_rebuild_way_without_nodes_keeps_a_multipolygon():
    way, nodes_cache = _multipolygon_building()

    assert rebuild_way_without_nodes(way, {2}, _ZN, _ZL, nodes_cache, category="barrier") is way


def _building_with_courtyard():
    """A 100 x 100 m building (nodes 1-5, 5 mid-edge) around a 40 x 40 m courtyard."""
    outer = [
        (_E0, _N0),
        (_E0 + 50, _N0),
        (_E0 + 100, _N0),
        (_E0 + 100, _N0 + 100),
        (_E0, _N0 + 100),
    ]
    nodes_cache = {
        nid: dict(zip(("lat", "lon"), utm.to_latlon(e, n, _ZN, _ZL), strict=True), tags={})
        for nid, (e, n) in enumerate(outer, 1)
    }
    hole = [(_E0 + 30, _N0 + 30), (_E0 + 70, _N0 + 30), (_E0 + 70, _N0 + 70), (_E0 + 30, _N0 + 70)]
    line = Polygon(outer, [hole])
    way = Way(id=-1, nodes=[1, 2, 3, 4, 5, 1], line=line, tags={"building": "yes"}, in_out="")
    return way, nodes_cache


def test_apply_node_position_overrides_keeps_the_holes():
    way, nodes_cache = _building_with_courtyard()
    lat, lon = utm.to_latlon(_E0 - 1, _N0, _ZN, _ZL)

    result = apply_node_position_overrides(
        way, {1: {"lat": lat, "lon": lon}}, _ZN, _ZL, nodes_cache, category="barrier"
    )

    assert len(result.line.interiors) == 1
    assert not result.line.covers(Point(_E0 + 50, _N0 + 50))


def test_rebuild_way_without_nodes_keeps_the_holes():
    way, nodes_cache = _building_with_courtyard()

    result = rebuild_way_without_nodes(way, {2}, _ZN, _ZL, nodes_cache, category="barrier")

    assert len(result.line.interiors) == 1
    assert result.line.area == pytest.approx(100 * 100 - 40 * 40, rel=1e-3)


# ── mapdata_to_geojson ────────────────────────────────────────────────────────


def test_mapdata_to_geojson_structure():
    road = Way(
        id=1,
        nodes=[10, 11],
        tags={"highway": "primary"},
        line=LineString([(_E0, _N0), (_E0 + 100, _N0)]).buffer(3.5),
        in_out="",
    )
    footway = Way(
        id=2,
        nodes=[12, 13],
        tags={"highway": "footway"},
        line=LineString([(_E0, _N0 + 50), (_E0 + 100, _N0 + 50)]).buffer(1.5),
        in_out="",
    )
    md = types.SimpleNamespace(
        zone_number=_ZN,
        zone_letter=_ZL,
        roads_list=[road],
        footways_list=[footway],
        barriers_list=[],
        crossroads_list=[],
        waypoints=np.array([[_E0, _N0]]),
    )
    fc = mapdata_to_geojson(md)
    assert fc["type"] == "FeatureCollection"
    categories = {f["properties"]["category"] for f in fc["features"]}
    assert "road" in categories
    assert "footway" in categories
    assert "waypoint" in categories


# ── annotation_store context manager ──────────────────────────────────────────


def test_annotation_store_saves_on_normal_exit(tmp_path):
    path = str(tmp_path / "store.json")
    with annotation_store(path) as store:
        store["annotations"].append({"id": "abc"})
    loaded = load_annotations(path)
    assert [a["id"] for a in loaded["annotations"]] == ["abc"]


def test_annotation_store_no_save_on_exception(tmp_path):
    path = str(tmp_path / "store.json")
    with annotation_store(path) as store:
        store["annotations"].append({"id": "keep"})
    with pytest.raises(RuntimeError), annotation_store(path) as store:  # noqa: PT012 - tests the exit path
        store["annotations"].append({"id": "discard"})
        raise RuntimeError("boom")
    loaded = load_annotations(path)
    assert [a["id"] for a in loaded["annotations"]] == ["keep"]


def test_annotation_store_concurrent_writers_no_lost_updates(tmp_path):
    # Without the per-path lock held across the whole load -> mutate -> save
    # cycle, concurrent read-modify-write sequences interleave and silently
    # drop each other's appends. All writes must survive.
    path = str(tmp_path / "store.json")
    n_threads, per_thread = 8, 10
    barrier = threading.Barrier(n_threads)

    def worker(tid):
        barrier.wait()
        for i in range(per_thread):
            with annotation_store(path) as store:
                store["annotations"].append({"id": f"{tid}-{i}"})

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ids = [a["id"] for a in load_annotations(path)["annotations"]]
    assert len(ids) == n_threads * per_thread
    assert len(set(ids)) == n_threads * per_thread
