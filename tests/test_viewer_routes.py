import ast
import base64
import io
import json
import logging
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import quote, unquote

import cv2
import numpy as np
import pytest
import utm
from conftest import STROMOVKA_FIXTURE
from shapely.geometry import LineString, box, shape

from map_data.map_data import MapData
from map_data.pathsolver.replan import grid_defaults
from map_data.pathsolver.route import RoutePlanningError
from map_data.utils.way import Way
from map_data.viewer import app as viewer_app
from map_data.viewer import cache as viewer_cache
from map_data.viewer.app import (
    ACCESS_TOKEN_COOKIE,
    MAX_CONTENT_LENGTH,
    SECURITY_HEADERS,
    _redact_token,
    create_app,
)
from map_data.viewer.cache import _file_signature, load_mapdata_cached
from map_data.viewer.routes import files as viewer_files
from map_data.viewer.routes import planning as viewer_planning
from map_data.viewer.routes import sharing as viewer_sharing
from map_data.viewer.routes.common import (
    MAX_FETCH_AREA_KM2,
    MAX_GRID_CELLS,
    _bbox_area_km2,
    get_merged_mapdata,
)
from map_data.viewer.tracker_routes import TRACKER_EXTENSION


def _make_mapdata(path):
    """
    Write a minimal valid .mapdata file with one footway to `path`.
    """
    lat, lon = 50.0, 14.0
    e, n, zn, zl = utm.from_latlon(lat, lon)
    waypoints = np.array([[e, n], [e + 100, n + 100]])
    md = MapData([waypoints, int(zn), zl], coords_type="array")
    way = Way(
        id=1,
        is_area=False,
        nodes=[101, 102],
        tags={"highway": "footway"},
        line=LineString([(e, n), (e + 50, n + 50)]),
        in_out="",
    )
    md.footways_list.append(way)
    lat2, lon2 = utm.to_latlon(e + 50, n + 50, int(zn), zl)  # where the line ends
    md.nodes_cache = {
        101: {"lat": lat, "lon": lon, "tags": {}},
        102: {"lat": lat2, "lon": lon2, "tags": {}},
    }
    md.save(str(path))


@pytest.fixture
def app_client(tmp_path):
    app = create_app(data_dir=str(tmp_path))
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, tmp_path


@pytest.fixture
def app_client_with_file(tmp_path):
    _make_mapdata(tmp_path / "test.mapdata")
    app = create_app(data_dir=str(tmp_path))
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, tmp_path, "test.mapdata"


def test_list_files_empty(app_client):
    client, _ = app_client
    resp = client.get("/api/files")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["mapdata"] == []
    assert data["gpx"] == []


def test_list_files_with_mapdata(app_client):
    client, tmp_path = app_client
    _make_mapdata(tmp_path / "mymap.mapdata")
    resp = client.get("/api/files")
    assert resp.status_code == 200
    assert "mymap.mapdata" in resp.get_json()["mapdata"]


def test_get_mapdata_missing_param(app_client):
    client, _ = app_client
    resp = client.get("/api/mapdata")
    assert resp.status_code == 400


def test_get_mapdata_not_found(app_client):
    client, _ = app_client
    resp = client.get("/api/mapdata?file=missing.mapdata")
    assert resp.status_code == 404


def test_get_mapdata_success(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.get(f"/api/mapdata?file={filename}")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["type"] == "FeatureCollection"
    assert "features" in data


def test_export_geojson_missing_param(app_client):
    client, _ = app_client
    resp = client.get("/api/export/geojson")
    assert resp.status_code == 400


def test_export_geojson_not_found(app_client):
    client, _ = app_client
    resp = client.get("/api/export/geojson?file=missing.mapdata")
    assert resp.status_code == 404


def test_export_geojson_success(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.get(f"/api/export/geojson?file={filename}")
    assert resp.status_code == 200
    assert resp.headers["Content-Type"].startswith("application/geo+json")
    disposition = resp.headers["Content-Disposition"]
    assert "attachment" in disposition
    assert "test.geojson" in disposition
    data = json.loads(resp.get_data(as_text=True))
    assert data["type"] == "FeatureCollection"
    assert "features" in data


def test_get_annotations_empty(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.get(f"/api/annotations?file={filename}")
    assert resp.status_code == 200
    assert resp.get_json()["annotations"] == []


_LINE = {"type": "LineString", "coordinates": [[14.0, 50.0], [14.001, 50.001]]}


def test_add_annotation(app_client_with_file):
    client, _, filename = app_client_with_file
    body = {
        "type": "obstacle",
        "geometry": _LINE,
        "properties": {},
    }
    resp = client.post(
        f"/api/annotations?file={filename}",
        data=json.dumps(body),
        content_type="application/json",
    )
    assert resp.status_code == 201
    data = resp.get_json()
    assert "id" in data
    assert data["type"] == "obstacle"


def test_update_annotation(app_client_with_file):
    client, _, filename = app_client_with_file
    body = {
        "type": "obstacle",
        "geometry": _LINE,
        "properties": {},
    }
    ann_id = client.post(
        f"/api/annotations?file={filename}",
        data=json.dumps(body),
        content_type="application/json",
    ).get_json()["id"]

    moved = {"type": "LineString", "coordinates": [[14.001, 50.001], [14.002, 50.002]]}
    update_body = {"geometry": moved}
    resp = client.put(
        f"/api/annotations/{ann_id}?file={filename}",
        data=json.dumps(update_body),
        content_type="application/json",
    )
    assert resp.status_code == 200
    assert resp.get_json()["geometry"] == moved


def test_annotation_unsupported_geometry_rejected(app_client_with_file):
    # The viewer cannot draw points, so a Point must not reach the store.
    client, _, filename = app_client_with_file
    point = {"type": "Point", "coordinates": [14.0, 50.0]}
    resp = client.post(
        f"/api/annotations?file={filename}",
        data=json.dumps({"geometry": point}),
        content_type="application/json",
    )
    assert resp.status_code == 400
    ann_id = client.post(
        f"/api/annotations?file={filename}",
        data=json.dumps({"geometry": _LINE}),
        content_type="application/json",
    ).get_json()["id"]
    resp = client.put(
        f"/api/annotations/{ann_id}?file={filename}",
        data=json.dumps({"geometry": point}),
        content_type="application/json",
    )
    assert resp.status_code == 400
    stored = client.get(f"/api/annotations?file={filename}").get_json()["annotations"]
    assert [a["geometry"] for a in stored] == [_LINE]


def test_delete_annotation(app_client_with_file):
    client, _, filename = app_client_with_file
    body = {
        "type": "obstacle",
        "geometry": _LINE,
        "properties": {},
    }
    ann_id = client.post(
        f"/api/annotations?file={filename}",
        data=json.dumps(body),
        content_type="application/json",
    ).get_json()["id"]

    resp = client.delete(f"/api/annotations/{ann_id}?file={filename}")
    assert resp.status_code == 204

    remaining = client.get(f"/api/annotations?file={filename}").get_json()["annotations"]
    assert all(a["id"] != ann_id for a in remaining)


def test_delete_annotation_not_found(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.delete(f"/api/annotations/nonexistent-uuid?file={filename}")
    assert resp.status_code == 404


def test_delete_way(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    resp = client.delete(
        f"/api/ways/1?file={filename}",
        data=json.dumps({"category": "footway", "label": ""}),
        content_type="application/json",
    )
    assert resp.status_code == 204

    ann_path = tmp_path / "test.annotations.json"
    with ann_path.open() as f:
        store = json.load(f)
    deleted_ids = {(d["id"] if isinstance(d, dict) else d) for d in store.get("deleted_ways", [])}
    assert 1 in deleted_ids


def test_annotations_of_a_map_in_a_subfolder_sit_beside_it(app_client):
    # Where the ROS nodes (annotation_path_for) read them.
    client, tmp_path = app_client
    (tmp_path / "sub").mkdir()
    _make_mapdata(tmp_path / "sub" / "test.mapdata")
    assert client.delete("/api/ways/1?file=sub/test.mapdata", json={}).status_code == 204
    assert (tmp_path / "sub" / "test.annotations.json").is_file()
    assert not (tmp_path / "test.annotations.json").exists()


def test_get_way_not_found(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.get(f"/api/ways/9999?file={filename}")
    assert resp.status_code == 404


# ── security ──────────────────────────────────────────────────────────────────


def test_path_traversal_rejected(app_client):
    client, _ = app_client
    resp = client.get("/api/mapdata?file=../../../etc/passwd")
    assert resp.status_code == 400


def test_path_traversal_nested_rejected(app_client):
    client, _ = app_client
    resp = client.get("/api/mapdata?file=sub/../../etc/passwd")
    assert resp.status_code == 400


def test_path_absolute_rejected(app_client):
    client, _ = app_client
    resp = client.get("/api/mapdata?file=/etc/passwd")
    assert resp.status_code == 400


def test_symlinked_mapdata_loads(tmp_path):
    # colcon --symlink-install makes share/map_data/data/*.mapdata symlinks
    # into build/, outside the data directory; the viewer must still open them.
    data_dir = tmp_path / "share" / "data"
    data_dir.mkdir(parents=True)
    target = tmp_path / "build" / "linked.mapdata"
    target.parent.mkdir()
    _make_mapdata(target)
    (data_dir / "linked.mapdata").symlink_to(target)

    app = create_app(data_dir=str(data_dir))
    app.config["TESTING"] = True
    with app.test_client() as client:
        assert "linked.mapdata" in client.get("/api/files").get_json()["mapdata"]
        resp = client.get("/api/mapdata?file=linked.mapdata")
        assert resp.status_code == 200
        assert resp.get_json()["type"] == "FeatureCollection"
        assert client.get("/api/mapdata?file=../build/linked.mapdata").status_code == 400


@pytest.mark.parametrize("filename", ["../x.mapdata", "missing.mapdata", "test.gpx"])
@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("post", "/api/annotations", {"type": "obstacle", "geometry": None}),
        ("put", "/api/ways/1/tags", {"tags": {"highway": "path"}}),
        ("delete", "/api/ways/1", {}),
    ],
)
def test_mutating_endpoint_rejects_bad_file(app_client_with_file, filename, method, url, body):
    client, tmp_path, _ = app_client_with_file
    (tmp_path / "test.gpx").write_text("<gpx/>")
    resp = getattr(client, method)(f"{url}?file={quote(filename)}", json=body)
    assert resp.status_code == (404 if filename == "missing.mapdata" else 400)
    for d in (tmp_path, tmp_path.parent):
        assert not list(d.glob("*.annotations.json"))


def test_create_app_starts_ros_once(tmp_path, monkeypatch):
    import sys
    from unittest.mock import MagicMock

    from map_data.viewer import app as app_mod
    from map_data.viewer.tracker_routes import TRACKER_EXTENSION

    rclpy = MagicMock()
    rclpy.ok.return_value = False
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.signals", MagicMock())
    monkeypatch.setattr(app_mod, "ROS_AVAILABLE", True)
    monkeypatch.setattr(app_mod, "tracker_node", None)
    monkeypatch.setattr(app_mod, "TrackerNode", MagicMock())
    thread = MagicMock()
    monkeypatch.setattr(app_mod.threading, "Thread", thread)

    a1 = create_app(data_dir=str(tmp_path))
    a2 = create_app(data_dir=str(tmp_path))
    assert rclpy.init.call_count == 1
    assert app_mod.TrackerNode.call_count == 1
    assert thread.call_count == 2  # spin + telemetry, not doubled
    assert a1.extensions[TRACKER_EXTENSION] is a2.extensions[TRACKER_EXTENSION]


# ── way tags ─────────────────────────────────────────────────────────────────


def _store(tmp_path, filename="test.mapdata"):
    return json.loads((tmp_path / filename.replace(".mapdata", ".annotations.json")).read_text())


def test_update_way_tags(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    body = {"tags": {"highway": "path"}, "category": "footway", "label": "test"}
    resp = client.put(
        f"/api/ways/1/tags?file={filename}",
        data=json.dumps(body),
        content_type="application/json",
    )
    assert resp.status_code == 204
    store = _store(tmp_path)
    assert store["tag_overrides"] == {"1": {"highway": "path"}}
    assert store["tag_override_meta"] == {"1": {"category": "footway", "label": "test"}}
    assert [(e["type"], e["id"]) for e in store["change_log"]] == [("tag", "1")]


def test_delete_way_tags(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    # Set tags first
    client.put(
        f"/api/ways/1/tags?file={filename}",
        data=json.dumps({"tags": {"highway": "path"}}),
        content_type="application/json",
    )
    resp = client.delete(f"/api/ways/1/tags?file={filename}")
    assert resp.status_code == 204
    store = _store(tmp_path)
    assert store["tag_overrides"] == {}
    assert store["tag_override_meta"] == {}
    assert store["change_log"] == []


# ── hide / show / restore ─────────────────────────────────────────────────────


def test_hide_way(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    body = {"category": "footway", "label": "test"}
    resp = client.put(
        f"/api/ways/1/hide?file={filename}",
        data=json.dumps(body),
        content_type="application/json",
    )
    assert resp.status_code == 204
    store = _store(tmp_path)
    assert store["hidden_ways"] == [{"id": 1, "category": "footway", "label": "test"}]
    assert not store.get("change_log"), "hiding is not an edit"


def test_show_way(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    body = {"category": "footway", "label": "test"}
    client.put(
        f"/api/ways/1/hide?file={filename}",
        data=json.dumps(body),
        content_type="application/json",
    )
    resp = client.put(
        f"/api/ways/1/show?file={filename}",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert resp.status_code == 204
    assert _store(tmp_path)["hidden_ways"] == []


def test_restore_way(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    # Delete first
    client.delete(
        f"/api/ways/1?file={filename}",
        data=json.dumps({"category": "footway", "label": ""}),
        content_type="application/json",
    )
    # Then restore
    resp = client.put(
        f"/api/ways/1/restore?file={filename}",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert resp.status_code == 204

    ann_path = tmp_path / "test.annotations.json"
    with ann_path.open() as f:
        store = json.load(f)
    deleted_ids = {(d["id"] if isinstance(d, dict) else d) for d in store.get("deleted_ways", [])}
    assert 1 not in deleted_ids


# ── node operations ───────────────────────────────────────────────────────────


def test_delete_way_node(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    resp = client.delete(f"/api/way_node?file={filename}&way_id=1&node_id=101")
    assert resp.status_code == 204
    store = _store(tmp_path)
    assert store["deleted_nodes"] == [{"way_id": 1, "node_id": 101}]
    assert [(e["type"], e["way_id"], e["node_id"]) for e in store["change_log"]] == [
        ("node", 1, 101)
    ]


def test_restore_way_node(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    client.delete(f"/api/way_node?file={filename}&way_id=1&node_id=101")
    assert _way_nodes(client, filename, 1) == []
    resp = client.put(f"/api/way_node/restore?file={filename}&way_id=1&node_id=101")
    assert resp.status_code == 204
    store = _store(tmp_path)
    assert store["deleted_nodes"] == []
    assert store["change_log"] == []
    assert [n["id"] for n in _way_nodes(client, filename, 1)] == [101, 102]


def test_move_way_nodes(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    lat, lon = 50.0, 14.0
    body = {"nodes": [{"id": 101, "lat": lat + 0.0001, "lon": lon + 0.0001}]}
    resp = client.put(
        f"/api/way_nodes/move?file={filename}&way_id=1",
        data=json.dumps(body),
        content_type="application/json",
    )
    assert resp.status_code == 204
    store = _store(tmp_path)
    assert store["node_position_overrides"] == {
        "1": {"101": {"lat": lat + 0.0001, "lon": lon + 0.0001}}
    }
    assert [(e["type"], e["id"]) for e in store["change_log"]] == [("move", 1)]
    assert _way_nodes(client, filename, 1)[0]["lat"] == pytest.approx(lat + 0.0001)


def test_undo_move_way_nodes(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    _move_node(client, filename, 1, 101, 50.0001, 14.0001)
    assert client.delete(f"/api/way_nodes/move?file={filename}&way_id=1").status_code == 204
    store = _store(tmp_path)
    assert store["node_position_overrides"] == {}
    assert store["change_log"] == []
    assert _way_nodes(client, filename, 1)[0]["lat"] == pytest.approx(50.0)


# ── way split ─────────────────────────────────────────────────────────────────


def _make_mapdata_3node(path):
    """
    Write a .mapdata file with a 3-node footway (so a middle split is possible).
    """
    lat, lon = 50.0, 14.0
    e, n, zn, zl = utm.from_latlon(lat, lon)
    waypoints = np.array([[e, n], [e + 100, n + 100]])
    md = MapData([waypoints, int(zn), zl], coords_type="array")
    way = Way(
        id=2,
        is_area=False,
        nodes=[201, 202, 203],
        tags={"highway": "footway"},
        line=LineString([(e, n), (e + 50, n + 50), (e + 100, n + 100)]),
        in_out="",
    )
    md.footways_list.append(way)
    lat2, lon2 = utm.to_latlon(e + 50, n + 50, int(zn), zl)
    lat3, lon3 = utm.to_latlon(e + 100, n + 100, int(zn), zl)
    md.nodes_cache = {
        201: {"lat": lat, "lon": lon, "tags": {}},
        202: {"lat": lat2, "lon": lon2, "tags": {}},
        203: {"lat": lat3, "lon": lon3, "tags": {}},
    }
    md.save(str(path))


@pytest.fixture
def app_client_3node(tmp_path):
    _make_mapdata_3node(tmp_path / "three.mapdata")
    app = create_app(data_dir=str(tmp_path))
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, tmp_path, "three.mapdata"


def test_split_way_endpoint_saves_split(app_client_3node):
    client, _, filename = app_client_3node
    body = {"way_id": 2, "node_id": 202}
    resp = client.post(
        f"/api/ways/split?file={filename}",
        data=json.dumps(body),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"] is True
    # The split should result in two segments
    assert len(data["segments"]) == 2


def test_split_way_undo(app_client_3node):
    client, _, filename = app_client_3node
    # First split
    client.post(
        f"/api/ways/split?file={filename}",
        data=json.dumps({"way_id": 2, "node_id": 202}),
        content_type="application/json",
    )
    # Undo the split
    resp = client.delete(f"/api/ways/split?file={filename}&way_id=2&node_id=202")
    assert resp.status_code == 200
    data = resp.get_json()
    # After undo, only one segment (original way)
    assert len(data["segments"]) == 1


def _mapdata_way_ids(client, filename):
    feats = client.get(f"/api/mapdata?file={filename}").get_json()["features"]
    return [f["properties"].get("id") for f in feats]


def test_unsplit_way_segment_keeps_plain_id(app_client_3node):
    # An unsplit way keeps its plain id, so deleting it is a way deletion
    # the full map load honours.
    client, _, filename = app_client_3node
    seg = client.get(f"/api/ways/2/segments?file={filename}").get_json()["segments"]
    assert [f["properties"]["id"] for f in seg] == [2]

    client.delete(f"/api/ways/{seg[0]['properties']['id']}?file={filename}", json={})
    assert 2 not in _mapdata_way_ids(client, filename)


def test_split_undo_moves_segment_deletion_to_plain_id(app_client_3node, tmp_path):
    client, _, filename = app_client_3node
    client.post(
        f"/api/ways/split?file={filename}",
        data=json.dumps({"way_id": 2, "node_id": 202}),
        content_type="application/json",
    )
    client.delete(f"/api/ways/2:0?file={filename}", json={})
    client.delete(f"/api/ways/2:1?file={filename}", json={})
    client.delete(f"/api/ways/split?file={filename}&way_id=2&node_id=202")

    store = json.loads((tmp_path / "three.annotations.json").read_text())
    assert [d["id"] for d in store["deleted_ways"]] == [2]
    assert 2 not in _mapdata_way_ids(client, filename)


def test_way_segments_skip_deleted_ways(app_client_3node):
    client, _, filename = app_client_3node
    client.post(f"/api/ways/split?file={filename}", json={"way_id": 2, "node_id": 202})

    def seg_ids():
        resp = client.get(f"/api/ways/2/segments?file={filename}")
        return [f["properties"]["id"] for f in resp.get_json()["segments"]]

    client.delete(f"/api/ways/2:1?file={filename}", json={})
    assert seg_ids() == ["2:0"]
    client.delete(f"/api/ways/2?file={filename}", json={})
    assert seg_ids() == []


def _way_nodes(client, filename, way_id):
    return client.get(f"/api/way_nodes?file={filename}&way_id={way_id}").get_json()["nodes"]


def _move_node(client, filename, way_id, node_id, lat, lon):
    resp = client.put(
        f"/api/way_nodes/move?file={filename}&way_id={way_id}",
        json={"nodes": [{"id": node_id, "lat": lat, "lon": lon}]},
    )
    assert resp.status_code == 204


def _split_at_202(client, filename):
    client.post(f"/api/ways/split?file={filename}", json={"way_id": 2, "node_id": 202})
    return _way_nodes(client, filename, "2:1")[0]["id"]


def test_split_detaches_the_ends_so_they_move_independently(app_client_3node):
    client, _, filename = app_client_3node
    orig = _way_nodes(client, filename, 2)[1]
    detached_id = _split_at_202(client, filename)
    assert detached_id < 0, "the second segment starts at its own copy of node 202"
    assert _way_nodes(client, filename, "2:0")[-1]["id"] == 202

    _move_node(client, filename, "2:1", detached_id, orig["lat"] + 1e-4, orig["lon"])

    assert _way_nodes(client, filename, "2:0")[-1]["lat"] == pytest.approx(orig["lat"])
    assert _way_nodes(client, filename, "2:1")[0]["lat"] == pytest.approx(orig["lat"] + 1e-4)
    seg1 = client.get(f"/api/ways/2:1?file={filename}").get_json()
    assert seg1["geometry"]["coordinates"][0][1] == pytest.approx(orig["lat"] + 1e-4)


def test_split_undo_drops_the_moves_of_both_ends(app_client_3node, tmp_path):
    client, _, filename = app_client_3node
    orig = _way_nodes(client, filename, 2)[1]
    detached_id = _split_at_202(client, filename)
    _move_node(client, filename, "2:0", 202, orig["lat"] - 1e-4, orig["lon"])
    _move_node(client, filename, "2:1", detached_id, orig["lat"] + 1e-4, orig["lon"])

    resp = client.delete(f"/api/ways/split?file={filename}&way_id=2&node_id=202")
    assert len(resp.get_json()["segments"]) == 1

    store = json.loads((tmp_path / "three.annotations.json").read_text())
    assert not store.get("detached_nodes")
    assert not store.get("node_position_overrides", {}).get("2")
    assert not any(e["type"] == "move" for e in store["change_log"])
    nodes = _way_nodes(client, filename, 2)
    assert [n["id"] for n in nodes] == [201, 202, 203]
    assert nodes[1]["lat"] == pytest.approx(orig["lat"])


def test_split_undo_keeps_moves_of_other_nodes(app_client_3node, tmp_path):
    client, _, filename = app_client_3node
    orig = _way_nodes(client, filename, 2)[0]
    _split_at_202(client, filename)
    _move_node(client, filename, "2:0", 201, orig["lat"] - 1e-4, orig["lon"])

    client.delete(f"/api/ways/split?file={filename}&way_id=2&node_id=202")

    assert _way_nodes(client, filename, 2)[0]["lat"] == pytest.approx(orig["lat"] - 1e-4)
    store = json.loads((tmp_path / "three.annotations.json").read_text())
    assert any(e["type"] == "move" for e in store["change_log"])


def test_deleting_an_added_split_node_removes_the_split(app_client_3node, tmp_path):
    client, _, filename = app_client_3node
    url = f"/api/way_node?file={filename}&way_id=2"
    added = client.post(url, json={"after_node_id": 201, "lat": 50.0001, "lon": 14.0001})
    added_id = added.get_json()["id"]
    client.post(f"/api/ways/split?file={filename}", json={"way_id": 2, "node_id": added_id})
    client.post(f"/api/ways/split?file={filename}", json={"way_id": 2, "node_id": 202})
    # Segments [201, A], [A', 202], [202', 203]; the last one is deleted.
    client.delete(f"/api/ways/2:2?file={filename}", json={})

    assert client.delete(f"{url}:0&node_id={added_id}").status_code == 204

    store = json.loads((tmp_path / "three.annotations.json").read_text())
    assert store["split_ways"] == {"2": [202]}
    [detached_202] = [d["id"] for d in store["detached_nodes"] if d["node_id"] == 202]
    assert len(store["detached_nodes"]) == 1
    assert [d["id"] for d in store["deleted_ways"]] == ["2:1"]
    assert not [e for e in store["change_log"] if e["type"] == "split" and e["node_id"] < 0]
    segments = client.get(f"/api/ways/2/segments?file={filename}").get_json()["segments"]
    assert [f["properties"]["id"] for f in segments] == ["2:0"]
    assert [n["id"] for n in _way_nodes(client, filename, "2:0")] == [201, 202]
    assert [n["id"] for n in _way_nodes(client, filename, "2:1")] == [detached_202, 203]


# ── fetch_area / upload_gpx area limit ──────────────────────────────────────


def test_bbox_area_km2_matches_known_scale():
    # ~1 deg lat is ~111km; 1x1 deg box near the equator is ~111x111 km
    assert _bbox_area_km2(0.0, 0.0, 1.0, 1.0) == pytest.approx(111.32 * 111.32, rel=0.01)


def test_fetch_area_rejects_oversized_bbox(app_client):
    client, _ = app_client
    # 1x1 deg box near Prague is ~7700 km^2, well over the limit
    assert _bbox_area_km2(50.0, 14.0, 51.0, 15.0) > MAX_FETCH_AREA_KM2
    resp = client.post(
        "/api/fetch_area",
        data=json.dumps(
            {
                "min_lat": 50.0,
                "max_lat": 51.0,
                "min_lon": 14.0,
                "max_lon": 15.0,
                "name": "too_big",
            },
        ),
        content_type="application/json",
    )
    assert resp.status_code == 400
    assert "km" in resp.get_data(as_text=True)


def test_fetch_area_limit_counts_the_download_margin(app_client):
    client, _ = app_client
    box = {"min_lat": 50.0, "max_lat": 50.044, "min_lon": 14.0, "max_lon": 14.068}
    assert _bbox_area_km2(box["min_lat"], box["min_lon"], box["max_lat"], box["max_lon"]) < (
        MAX_FETCH_AREA_KM2
    )
    resp = client.post("/api/fetch_area", json={**box, "name": "edge", "grid_margin": 150})
    assert resp.status_code == 400
    assert "margin" in resp.get_json()["error"]


def test_fetch_area_rejects_non_numeric_bbox(app_client):
    client, _ = app_client
    resp = client.post(
        "/api/fetch_area",
        json={"min_lat": "50", "max_lat": 50.01, "min_lon": 14.0, "max_lon": 14.01, "name": "x"},
    )
    assert resp.status_code == 400


def test_fetch_area_accepts_small_bbox_and_completes(app_client, mock_overpass_client):
    client, tmp_path = app_client
    resp = client.post(
        "/api/fetch_area",
        data=json.dumps(
            {
                "min_lat": 50.000,
                "max_lat": 50.001,
                "min_lon": 14.000,
                "max_lon": 14.001,
                "name": "small",
            },
        ),
        content_type="application/json",
    )
    assert resp.status_code == 200
    task = _poll_fetch(client, resp.get_json()["task_id"])
    assert task["status"] == "done"
    assert task["result"] == {
        "filename": "small.mapdata",
        "roads": 0,
        "footways": 1,
        "barriers": 0,
        "crossroads": 0,
    }
    md = MapData.load(str(tmp_path / "small.mapdata"))
    assert [(w.id, w.nodes) for w in md.footways_list] == [(101, [1, 2])]


def test_fetch_area_sweeps_stale_terminal_tasks(app_client, mock_overpass_client):
    client, _ = app_client
    now = time.time()
    stale = now - viewer_files.FETCH_TASK_RETENTION_S - 1
    injected = {
        "stale-done": {"status": "done", "result": {}, "completed_at": stale},
        "stale-failed": {"status": "failed", "error": "boom", "completed_at": stale},
        "fresh-done": {"status": "done", "result": {}, "completed_at": now},
        "unstamped-done": {"status": "done", "result": {}},
        "still-running": {"status": "querying", "detail": "…"},
    }
    viewer_files._fetch_tasks.update(injected)
    try:
        resp = client.post(
            "/api/fetch_area",
            data=json.dumps(
                {
                    "min_lat": 50.000,
                    "max_lat": 50.001,
                    "min_lon": 14.000,
                    "max_lon": 14.001,
                    "name": "sweep",
                },
            ),
            content_type="application/json",
        )
        assert resp.status_code == 200
        task_id = resp.get_json()["task_id"]
        # Abandoned terminal tasks past the retention window are swept.
        assert "stale-done" not in viewer_files._fetch_tasks
        assert "stale-failed" not in viewer_files._fetch_tasks
        # Recent terminal, non-terminal, and the new task all survive.
        assert "fresh-done" in viewer_files._fetch_tasks
        assert "still-running" in viewer_files._fetch_tasks
        assert task_id in viewer_files._fetch_tasks
        # A terminal task never polled gets its retention clock started.
        assert "unstamped-done" in viewer_files._fetch_tasks
        assert viewer_files._fetch_tasks["unstamped-done"]["completed_at"] >= now
        # The sweep never stamps non-terminal tasks.
        assert "completed_at" not in viewer_files._fetch_tasks["still-running"]
    finally:
        for key in injected:
            viewer_files._fetch_tasks.pop(key, None)


def test_upload_gpx_rejects_oversized_track(app_client):
    client, _ = app_client
    gpx_content = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">\n'
        '  <wpt lat="50.0" lon="14.0"/>\n'
        '  <wpt lat="51.0" lon="15.0"/>\n'
        "</gpx>"
    )
    data = {"file": (io.BytesIO(gpx_content.encode()), "big_track.gpx")}
    resp = client.post("/api/upload_gpx", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "km" in resp.get_data(as_text=True)


_TWO_WPT_GPX = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">\n'
    '  <wpt lat="50.0" lon="14.0"/>\n'
    '  <wpt lat="50.001" lon="14.001"/>\n'
    "</gpx>"
)


@pytest.mark.parametrize(
    ("content", "options"),
    [
        (b"not xml", "{}"),
        (b'<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"/>', "{}"),
        (_TWO_WPT_GPX.encode(), '{"grid_margin": "abc"}'),
    ],
)
def test_upload_gpx_bad_input_is_a_client_error(app_client, content, options):
    client, tmp_path = app_client
    data = {"file": (io.BytesIO(content), "bad.gpx"), "options": options}
    resp = client.post("/api/upload_gpx", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "error" in resp.get_json()
    assert not list(tmp_path.glob("*.mapdata"))


# ── virtual way IDs ───────────────────────────────────────────────────────────


def test_delete_way_valid_virtual_id(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    resp = client.delete(
        f"/api/ways/1:0?file={filename}",
        data=json.dumps({"category": "footway", "label": ""}),
        content_type="application/json",
    )
    assert resp.status_code == 204

    with (tmp_path / "test.annotations.json").open() as f:
        store = json.load(f)
    deleted_ids = {(d["id"] if isinstance(d, dict) else d) for d in store["deleted_ways"]}
    assert "1:0" in deleted_ids


@pytest.mark.parametrize(
    "bad_id",
    [
        "1:evil",
        "1:0');alert(1);('",
        "1:0:1",
        "abc",
        "1:",
        "1:<img src=x onerror=alert(1)>",
    ],
)
def test_delete_way_invalid_virtual_id_rejected(app_client_with_file, bad_id):
    client, tmp_path, filename = app_client_with_file
    resp = client.delete(
        f"/api/ways/{quote(bad_id, safe='')}?file={filename}",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert resp.status_code == 400
    # Nothing may have been written to the store
    assert not (tmp_path / "test.annotations.json").exists()


def test_restore_way_invalid_virtual_id_rejected(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.put(
        f"/api/ways/{quote('1:evil', safe='')}/restore?file={filename}",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert resp.status_code == 400


def test_delete_way_node_valid_virtual_way_id(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    resp = client.delete(f"/api/way_node?file={filename}&way_id=1:0&node_id=101")
    assert resp.status_code == 204

    with (tmp_path / "test.annotations.json").open() as f:
        store = json.load(f)
    assert {"way_id": "1:0", "node_id": 101} in store["deleted_nodes"]


def test_delete_way_node_invalid_virtual_way_id_rejected(app_client_with_file):
    client, _, filename = app_client_with_file
    bad = quote("1:0');alert(1);('", safe="")
    resp = client.delete(f"/api/way_node?file={filename}&way_id={bad}&node_id=101")
    assert resp.status_code == 400


# ── request size limit ────────────────────────────────────────────────────────


def test_max_content_length_configured(app_client):
    client, _ = app_client
    assert client.application.config["MAX_CONTENT_LENGTH"] == MAX_CONTENT_LENGTH
    assert MAX_CONTENT_LENGTH == 100 * 1024 * 1024


def test_socketio_is_pinned_to_threading():
    # The telemetry broadcaster and the ROS spin are OS threads that emit.
    assert viewer_app.socketio.server_options.get("async_mode") == "threading"


# ── access token auth / CSRF ──────────────────────────────────────────────────


def test_auth_get_with_cookie_accepted(app_client, monkeypatch):
    client, _ = app_client
    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "sekret")
    assert client.get("/api/files").status_code == 401
    client.set_cookie(ACCESS_TOKEN_COOKIE, "sekret")
    assert client.get("/api/files").status_code == 200


@pytest.mark.parametrize("token", ["sekret", None])
def test_auth_mutating_without_csrf_header_rejected(app_client_with_file, monkeypatch, token):
    client, _, filename = app_client_with_file
    client.environ_base.pop("HTTP_X_REQUESTED_WITH")  # a cross-site form or no-cors fetch
    if token:
        monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", token)
        client.set_cookie(ACCESS_TOKEN_COOKIE, token)
    else:
        monkeypatch.delenv("MAP_DATA_ACCESS_TOKEN", raising=False)
    resp = client.delete(
        f"/api/ways/1?file={filename}",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert resp.status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_viewer_gets_no_token(tmp_path, monkeypatch, host):
    from map_data.viewer import app as viewer_app

    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "")  # unset, and restored after the test
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    viewer_app._ensure_access_token(host, 5000)
    assert os.environ["MAP_DATA_ACCESS_TOKEN"] == ""
    assert not (tmp_path / "map_data").exists()


def test_lan_viewer_keeps_a_private_token(tmp_path, monkeypatch):
    from map_data.viewer import app as viewer_app

    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "")  # unset, and restored after the test
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    viewer_app._ensure_access_token("0.0.0.0", 5000)
    token = os.environ["MAP_DATA_ACCESS_TOKEN"]
    path = tmp_path / "map_data" / "access_token"
    assert path.read_text().strip() == token
    assert path.stat().st_mode & 0o777 == 0o600

    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "")
    viewer_app._ensure_access_token("0.0.0.0", 5000)  # restart: same token, cookies stay valid
    assert os.environ["MAP_DATA_ACCESS_TOKEN"] == token

    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "explicit")
    viewer_app._ensure_access_token("0.0.0.0", 5000)
    assert os.environ["MAP_DATA_ACCESS_TOKEN"] == "explicit"


def test_auth_mutating_cookie_with_csrf_header_accepted(app_client_with_file, monkeypatch):
    client, _, filename = app_client_with_file
    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "sekret")
    client.set_cookie(ACCESS_TOKEN_COOKIE, "sekret")
    resp = client.delete(
        f"/api/ways/1?file={filename}",
        data=json.dumps({}),
        content_type="application/json",
        headers={"X-Requested-With": "XMLHttpRequest"},
    )
    assert resp.status_code == 204


def test_auth_mutating_token_header_accepted(app_client_with_file, monkeypatch):
    client, _, filename = app_client_with_file
    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "sekret")
    resp = client.delete(
        f"/api/ways/1?file={filename}",
        data=json.dumps({}),
        content_type="application/json",
        headers={"X-Access-Token": "sekret"},
    )
    assert resp.status_code == 204


def test_auth_wrong_token_header_rejected(app_client_with_file, monkeypatch):
    client, _, filename = app_client_with_file
    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "sekret")
    resp = client.delete(
        f"/api/ways/1?file={filename}",
        data=json.dumps({}),
        content_type="application/json",
        headers={"X-Access-Token": "wrong"},
    )
    assert resp.status_code == 401


# ── annotation store concurrency ──────────────────────────────────────────────


def test_add_way_node_concurrent_ids_unique(app_client_with_file):
    # Two concurrent adds must not mint the same min(existing_ids)-1 synthetic
    # ID or lose each other's entries.
    client, tmp_path, filename = app_client_with_file
    app = client.application
    n = 4
    barrier = threading.Barrier(n)
    results = []
    results_lock = threading.Lock()

    def worker():
        c = app.test_client()
        barrier.wait()
        resp = c.post(
            f"/api/way_node?file={filename}&way_id=1",
            data=json.dumps({"after_node_id": 101, "lat": 50.0, "lon": 14.0}),
            content_type="application/json",
        )
        with results_lock:
            results.append(resp.get_json()["id"])

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(results) == [-4, -3, -2, -1]
    with (tmp_path / "test.annotations.json").open() as f:
        store = json.load(f)
    assert len(store["added_nodes"]) == n


def test_add_way_node_rejects_non_integer_after_node_id(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.post(
        f"/api/way_node?file={filename}&way_id=1",
        json={"after_node_id": "abc", "lat": 50.0, "lon": 14.0},
    )
    assert resp.status_code == 400


# ── added node resolution round-trip ─────────────────────────────────────────


def test_add_way_node_and_resolution_round_trip(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.post(
        f"/api/way_node?file={filename}&way_id=1",
        data=json.dumps({"after_node_id": 101, "lat": 50.00025, "lon": 14.00025}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    new_id = resp.get_json()["id"]
    assert new_id == -1

    nodes = client.get(f"/api/way_nodes?file={filename}&way_id=1").get_json()["nodes"]
    assert [n["id"] for n in nodes] == [101, new_id, 102]
    added = next(n for n in nodes if n["id"] == new_id)
    assert added["lat"] == pytest.approx(50.00025)
    assert added["lon"] == pytest.approx(14.00025)


def test_get_way_draws_an_added_node_of_a_buffered_way_with_a_move(footway_network_mapdata):
    path, lat0, _ = footway_network_mapdata
    client = create_app(data_dir=str(path.parent)).test_client()
    url = f"?file={path.name}&way_id=1"
    # Halfway along the first 100 m leg of way 1, a buffered polygon.
    resp = client.post(
        f"/api/way_node{url}", json={"after_node_id": 101, "lat": lat0, "lon": 14.0007}
    )
    assert resp.status_code == 200
    end = _way_nodes(client, path.name, 1)[-1]
    _move_node(client, path.name, 1, 103, end["lat"] + 1e-5, end["lon"])

    got = shape(client.get(f"/api/ways/1?file={path.name}").get_json()["geometry"])
    [merged] = _way_features(client, path.name, 1)  # the map load places the added node right
    want = shape(merged["geometry"])
    assert got.symmetric_difference(want).area < 0.01 * want.area


# ── cost grid ────────────────────────────────────────────────────────────────


def _decode_png_rgba(data_url):
    assert data_url.startswith("data:image/png;base64,")
    png = np.frombuffer(base64.b64decode(data_url.split(",", 1)[1]), np.uint8)
    return cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)


def test_cost_grid_small_bbox_returns_image(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.get(
        f"/api/cost_grid?file={filename}&min_lat=50.0&min_lon=14.0&max_lat=50.0005&max_lon=14.0005",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    (south, west), (north, east) = data["bounds"]
    # The image covers the 1 m-cell grid laid over the requested box.
    assert south == pytest.approx(50.0, abs=2e-5)
    assert west == pytest.approx(14.0, abs=3e-5)
    assert north == pytest.approx(50.0005, abs=2e-5)
    assert east == pytest.approx(14.0005, abs=3e-5)
    rgba = _decode_png_rgba(data["image"])
    assert rgba.shape[2] == 4
    alphas = set(np.unique(rgba[..., 3]).tolist())
    assert {153, 102} <= alphas  # the footway's path cells and open terrain


def test_cost_grid_shows_obstacles(tmp_path):
    e, n, zn, zl = utm.from_latlon(50.0, 14.0)
    md = MapData([np.array([[e, n], [e + 100, n + 100]]), int(zn), zl], coords_type="array")
    md.barriers_list.append(
        Way(id=2, nodes=[], tags={"barrier": "wall"}, line=box(e + 10, n + 10, e + 40, n + 40))
    )
    md.save(str(tmp_path / "wall.mapdata"))
    client = create_app(data_dir=str(tmp_path)).test_client()

    resp = client.get(
        "/api/cost_grid?file=wall.mapdata&min_lat=50.0&min_lon=14.0&max_lat=50.0005&max_lon=14.0005"
    )

    rgba = _decode_png_rgba(resp.get_json()["image"])
    assert (rgba[..., 3] == 255).any()  # the wall is drawn opaque black
    assert not rgba[rgba[..., 3] == 255][:, :3].any()


def test_cost_grid_image_resamples_utm_cells_onto_latlon_pixels():
    # 200 x 100 one-metre cells near Prague (meridian convergence ~0.4 deg), with
    # one column band per colour class.
    zn, zl = 33, "U"
    x0, y0, _, _ = utm.from_latlon(50.1, 14.42, zn, zl)
    low = (x0, y0)
    xs, _ = np.meshgrid(np.arange(200) + 0.5, np.arange(100) + 0.5)
    band_cost = np.array([0.0, 0.425, 0.95, np.inf])
    costs = band_cost[(xs // 50).astype(int)]

    rgba, ((s, w), (n, e)) = viewer_planning._cost_grid_image(costs, low, 1.0, 0.9, 0.85, zn, zl)
    expected_by_band = [(68, 1, 84, 153), (42, 120, 142, 153), (68, 68, 68, 102), (0, 0, 0, 255)]
    height, width, _ = rgba.shape
    seen_outside = False
    for row in range(height):
        for col in range(width):
            lat = n - (row + 0.5) * (n - s) / height
            lon = w + (col + 0.5) * (e - w) / width
            px, py, _, _ = utm.from_latlon(lat, lon, zn, zl)
            cx, cy = math.floor(px - x0), math.floor(py - y0)
            if 0 <= cx < 200 and 0 <= cy < 100:
                expected = expected_by_band[cx // 50]
            else:
                expected = (0, 0, 0, 0)
                seen_outside = True
            assert tuple(rgba[row, col]) == expected, (row, col)
    # The rotated grid leaves transparent corners in its lat/lon bounding box.
    assert seen_outside


def test_cost_grid_covers_every_corner_of_the_box(app_client_with_file):
    # West of zone 33's central meridian the UTM grid is rotated ~0.8 deg against
    # lat/lon, so a grid spanned by the SW and NE corners alone misses a sliver
    # at the SE corner (~5 m over this 360 m wide box).
    client, _, filename = app_client_with_file
    s0, w0, n0, e0 = 50.0, 14.0, 50.003, 14.005
    data = client.get(
        f"/api/cost_grid?file={filename}&min_lat={s0}&min_lon={w0}&max_lat={n0}&max_lon={e0}"
    ).get_json()
    (s, w), (n, e) = data["bounds"]
    rgba = _decode_png_rgba(data["image"])
    height, width, _ = rgba.shape
    lat = n - (np.arange(height) + 0.5) * (n - s) / height
    lon = w + (np.arange(width) + 0.5) * (e - w) / width
    rows = (lat > s0 + 1e-5) & (lat < n0 - 1e-5)  # one 1 m cell in from the edges
    cols = (lon > w0 + 2e-5) & (lon < e0 - 2e-5)
    assert (rgba[np.ix_(rows, cols)][..., 3] > 0).all()


def test_cost_grid_draws_only_the_allowed_ways(app_client_with_file):
    client, _, filename = app_client_with_file
    bbox = "min_lat=50.0&min_lon=14.0&max_lat=50.0005&max_lon=14.0005"
    url = f"/api/cost_grid?file={filename}&{bbox}"

    def alphas(allowed):
        data = client.get(f"{url}&allowed_ways={allowed}").get_json()
        return set(np.unique(_decode_png_rgba(data["image"])[..., 3]).tolist())

    assert 153 in alphas("footway,road")  # the footway's path cells
    assert 153 not in alphas("road")
    assert client.get(f"{url}&allowed_ways=footway,stairs").status_code == 400


def test_cost_grid_leaves_out_ways_the_planner_refuses(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    md = MapData.load(str(tmp_path / filename))
    md.footways_list[0].tags["highway"] = "steps"  # refused like in /api/create_replan
    md.save(str(tmp_path / filename))
    bbox = "min_lat=50.0&min_lon=14.0&max_lat=50.0005&max_lon=14.0005"

    data = client.get(f"/api/cost_grid?file={filename}&{bbox}").get_json()

    assert 153 not in set(np.unique(_decode_png_rgba(data["image"])[..., 3]).tolist())


def test_cost_grid_oversized_bbox_rejected(app_client_with_file):
    client, _, filename = app_client_with_file
    # 0.1 x 0.1 deg near Prague is ~80 km^2 -> ~80M cells at 1 m, over the cap
    assert _bbox_area_km2(50.0, 14.0, 50.1, 14.1) * 1e6 > MAX_GRID_CELLS
    resp = client.get(
        f"/api/cost_grid?file={filename}&min_lat=50.0&min_lon=14.0&max_lat=50.1&max_lon=14.1",
    )
    assert resp.status_code == 400
    assert "cell" in resp.get_data(as_text=True)


def test_cost_grid_inverted_bbox_rejected(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.get(
        f"/api/cost_grid?file={filename}&min_lat=50.001&min_lon=14.0&max_lat=50.0&max_lon=14.001",
    )
    assert resp.status_code == 400


@pytest.mark.parametrize("bad_value", ["abc", "nan", "inf", "1e999"])
def test_cost_grid_non_numeric_bbox_rejected(app_client_with_file, bad_value):
    client, _, filename = app_client_with_file
    resp = client.get(
        f"/api/cost_grid?file={filename}"
        f"&min_lat={bad_value}&min_lon=14.0&max_lat=50.001&max_lon=14.001",
    )
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "bad_costs",
    [
        "not-json",
        '["footway"]',
        '{"footway": "cheap"}',
        '{"footway": -1}',
        '{"footway": NaN}',
    ],
)
def test_cost_grid_malformed_cost_dict_rejected(app_client_with_file, bad_costs):
    client, _, filename = app_client_with_file
    resp = client.get(
        f"/api/cost_grid?file={filename}"
        "&min_lat=50.0&min_lon=14.0&max_lat=50.0005&max_lon=14.0005"
        f"&highway_costs={quote(bad_costs, safe='')}",
    )
    assert resp.status_code == 400


# ── planner_defaults ─────────────────────────────────────────────────────────


class _FakeTracker:
    planner_node = "/route_planner"

    def __init__(self, params):
        self.params = params
        self.asked = None

    def planner_parameters(self, names):
        self.asked = names
        return self.params


def test_node_planner_parameters_are_route_planner_parameters():
    src = (Path(__file__).resolve().parents[1] / "map_data" / "route_planner.py").read_text()
    assign = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PLANNER_PARAMETERS"
    )
    assert set(viewer_planning.NODE_PLANNER_PARAMETERS) <= set(ast.literal_eval(assign.value))


def test_planner_defaults_from_yaml_without_planner_node(app_client):
    client, _ = app_client
    client.application.extensions.pop(TRACKER_EXTENSION, None)
    data = client.get("/api/planner_defaults").get_json()
    assert data["source"] == "yaml"
    assert "node" not in data
    assert data["cell_size"] == grid_defaults()["cell_size"]


@pytest.mark.parametrize("answer", [None, {}])
def test_planner_defaults_from_yaml_when_planner_node_is_silent(app_client, answer):
    client, _ = app_client
    client.application.extensions[TRACKER_EXTENSION] = _FakeTracker(answer)
    assert client.get("/api/planner_defaults").get_json()["source"] == "yaml"


def test_planner_defaults_from_planner_node(app_client):
    client, _ = app_client
    node = _FakeTracker({"simplify_path": False, "cell_size": 0.5})
    client.application.extensions[TRACKER_EXTENSION] = node
    data = client.get("/api/planner_defaults").get_json()
    assert node.asked == viewer_planning.NODE_PLANNER_PARAMETERS
    assert (data["source"], data["node"]) == ("route_planner", "/route_planner")
    assert (data["simplify_path"], data["cell_size"]) == (False, 0.5)
    # Keys the node does not report keep the file's values
    assert data["smooth_path"] == grid_defaults()["smooth_path"]
    assert data["highway_costs"]


# ── create_replan ────────────────────────────────────────────────────────────


def _replan_body(filename, **overrides):
    body = {
        "points": [[50.0, 14.0], [50.0005, 14.0005]],
        "file": filename,
        "algorithm": "rrt",  # what the viewer sends for All terrain
        "sub_algorithm": "astar",
        "cell_size": 1.0,
    }
    body.update(overrides)
    return body


def test_create_replan_minimal_grid_request(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.post(
        "/api/create_replan",
        data=json.dumps(_replan_body(filename)),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["retrieveNum"] in (-1, 0)
    assert data["newPath"] is not None
    for lat, lon in data["newPath"]:
        assert 49.9 < lat < 50.1
        assert 13.9 < lon < 14.1


def test_create_replan_defaults_come_from_grid_defaults(app_client_with_file, monkeypatch):
    client, _, filename = app_client_with_file
    defaults = {
        "cell_size": 0.5,
        "inflate_obstacles": 0.0,
        "simplify_path": False,
        "smooth_path": True,
    }
    monkeypatch.setattr(viewer_planning, "grid_defaults", lambda: defaults)
    seen = {}

    def fake_plan_route(md, points, **kwargs):
        seen.update(kwargs)
        raise RoutePlanningError("no_path", "stop here")

    monkeypatch.setattr(viewer_planning, "plan_route", fake_plan_route)
    body = {"points": [[50.0, 14.0], [50.0005, 14.0005]], "file": filename, "algorithm": "rrt"}
    assert client.post("/api/create_replan", json=body).status_code == 200
    assert {k: seen[k] for k in defaults} == defaults


@pytest.mark.parametrize(("extra", "expected"), [({}, None), ({"sub_algorithm": "astar"}, "astar")])
def test_create_replan_leaves_the_grid_search_to_plan_route(
    app_client_with_file, monkeypatch, extra, expected
):
    # plan_route derives a missing sub_algorithm from algorithm: "rrt" alone runs RRT*.
    client, _, filename = app_client_with_file
    seen = {}

    def fake_plan_route(md, points, **kwargs):
        seen.update(kwargs)
        raise RoutePlanningError("no_path", "stop here")

    monkeypatch.setattr(viewer_planning, "plan_route", fake_plan_route)
    body = {"points": [[50.0, 14.0], [50.0005, 14.0005]], "file": filename, "algorithm": "rrt"}
    body.update(extra)
    assert client.post("/api/create_replan", json=body).status_code == 200
    assert seen["sub_algorithm"] == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"cell_size": 0.001},
        {"cell_size": 100},
        {"cell_size": "0.25"},
        {"cell_size": True},
        {"inflate_obstacles": -1},
        {"inflate_obstacles": 100},
        {"highway_costs": "footway"},
        {"highway_costs": {"footway": "cheap"}},
        {"highway_costs": {"footway": -0.5}},
        {"surface_costs": ["asphalt"]},
        {"points": [[50.0, 14.0], ["x", 14.0]]},
        {"points": [[50.0, 14.0], [91.0, 14.0]]},
        {"points": "not-a-list"},
        {"simplify_path": "yes"},
        {"allowed_ways": "footway"},
        {"grid_cost_weight": "heavy"},
        {"transfer_id": 42},
        {"algorithm": "Graph"},
    ],
)
def test_create_replan_invalid_params_rejected(app_client_with_file, overrides):
    client, _, filename = app_client_with_file
    resp = client.post(
        "/api/create_replan",
        data=json.dumps(_replan_body(filename, **overrides)),
        content_type="application/json",
    )
    assert resp.status_code == 400


def test_create_replan_start_outside_the_map_fails_not_cancels(app_client_with_file):
    client, _, filename = app_client_with_file
    body = _replan_body(filename, points=[[49.0, 13.0], [50.0005, 14.0005]])
    data = client.post("/api/create_replan", json=body).get_json()
    assert data["status"] == "failed"
    assert data["reason"] == "start_outside_map"


def test_create_replan_missing_points_rejected(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.post(
        "/api/create_replan",
        data=json.dumps({"file": filename}),
        content_type="application/json",
    )
    assert resp.status_code == 400


def test_create_replan_grid_cell_budget_rejected(app_client_with_file):
    client, _, filename = app_client_with_file
    # The tiny cell size makes even this small map's clipped planning bbox
    # (~400 m x 400 m incl. grid margin) exceed the cell budget.
    body = _replan_body(
        filename,
        cell_size=0.05,
        points=[[49.999, 13.999], [50.002, 14.003]],
    )
    resp = client.post(
        "/api/create_replan",
        data=json.dumps(body),
        content_type="application/json",
    )
    assert resp.status_code == 400
    assert "cell" in resp.get_data(as_text=True)


def test_create_replan_graph_follows_edits_despite_caching(app_client_with_file):
    """The cached merged map and graph planner are rebuilt after each annotation edit."""
    client, _, filename = app_client_with_file
    e, n, zn, zl = utm.from_latlon(50.0, 14.0)
    points = [list(utm.to_latlon(e + d, n + d, zn, zl)) for d in (5, 45)]
    body = {"file": filename, "points": points, "algorithm": "graph"}
    way = {"data": json.dumps({"category": "footway"}), "content_type": "application/json"}

    assert client.post("/api/create_replan", json=body).get_json()["newPath"]
    assert client.post("/api/create_replan", json=body).get_json()["newPath"]  # warm cache
    assert client.delete(f"/api/ways/1?file={filename}", **way).status_code == 204
    assert client.post("/api/create_replan", json=body).get_json()["newPath"] is None
    assert client.put(f"/api/ways/1/restore?file={filename}", **way).status_code == 204
    assert client.post("/api/create_replan", json=body).get_json()["newPath"]


# ── upload_mapdata ───────────────────────────────────────────────────────────


def _mapdata_bytes(tmp_path):
    src_dir = tmp_path / "upload_src"
    src_dir.mkdir(exist_ok=True)
    src = src_dir / "orig.mapdata"
    if not src.exists():
        _make_mapdata(src)
    return src.read_bytes()


def test_upload_mapdata_valid(app_client):
    client, tmp_path = app_client
    payload = _mapdata_bytes(tmp_path)
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(payload), "uploaded.mapdata")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert resp.get_json()["filename"] == "uploaded.mapdata"
    assert (tmp_path / "uploaded.mapdata").is_file()


def test_upload_mapdata_without_hard_links(app_client, monkeypatch):
    # FAT and some FUSE mounts refuse os.link.
    client, tmp_path = app_client
    monkeypatch.setattr(os, "link", MagicMock(side_effect=PermissionError("EPERM")))
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(_mapdata_bytes(tmp_path)), "fat.mapdata")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert resp.get_json()["filename"] == "fat.mapdata"
    assert (tmp_path / "fat.mapdata").is_file()


def test_upload_mapdata_invalid_extension_rejected(app_client):
    client, tmp_path = app_client
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(b"whatever"), "notmap.txt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert not (tmp_path / "notmap.txt").exists()


def test_upload_mapdata_invalid_content_deleted(app_client):
    client, tmp_path = app_client
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(b"this is not a mapdata file"), "bad.mapdata")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    # The failed upload must not be left behind in the data dir
    assert not (tmp_path / "bad.mapdata").exists()


def test_upload_mapdata_duplicate_name_disambiguated(app_client):
    client, tmp_path = app_client
    payload = _mapdata_bytes(tmp_path)
    first = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(payload), "dup.mapdata")},
        content_type="multipart/form-data",
    )
    assert first.get_json()["filename"] == "dup.mapdata"
    second = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(payload), "dup.mapdata")},
        content_type="multipart/form-data",
    )
    assert second.status_code == 200
    assert second.get_json()["filename"] == "dup_1.mapdata"
    assert (tmp_path / "dup.mapdata").is_file()
    assert (tmp_path / "dup_1.mapdata").is_file()


def test_upload_mapdata_normalises_extension_case(app_client):
    client, tmp_path = app_client
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(_mapdata_bytes(tmp_path)), "UP.MAPDATA")},
        content_type="multipart/form-data",
    )
    assert resp.get_json()["filename"] == "UP.mapdata"
    assert "UP.mapdata" in client.get("/api/files").get_json()["mapdata"]


def test_upload_mapdata_skips_a_name_with_a_leftover_store(app_client):
    client, tmp_path = app_client
    (tmp_path / "dup.annotations.json").write_text('{"deleted_ways": [{"id": 1}]}')
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(_mapdata_bytes(tmp_path)), "dup.mapdata")},
        content_type="multipart/form-data",
    )
    assert resp.get_json()["filename"] == "dup_1.mapdata"


def _poll_fetch(client, task_id):
    for _ in range(100):
        task = client.get(f"/api/fetch_area/{task_id}").get_json()
        if task["status"] in ("done", "failed"):
            return task
        time.sleep(0.05)
    raise AssertionError("fetch task did not finish")


def test_fetch_area_does_not_overwrite_an_existing_map(app_client, mock_overpass_client):
    client, tmp_path = app_client
    (tmp_path / "small.mapdata").write_text("old")
    bbox = {"min_lat": 50.0, "max_lat": 50.001, "min_lon": 14.0, "max_lon": 14.001}
    resp = client.post("/api/fetch_area", json={**bbox, "name": "small"})
    task = _poll_fetch(client, resp.get_json()["task_id"])
    assert task["result"]["filename"] == "small_1.mapdata"
    assert (tmp_path / "small.mapdata").read_text() == "old"


def test_fetch_area_reserves_its_path_until_it_saves(app_client, mock_overpass_client):
    client, tmp_path = app_client
    release = threading.Event()
    canned = mock_overpass_client.query_raw.return_value

    def _blocked_query(*args, **kwargs):
        release.wait(5)
        return canned

    mock_overpass_client.query_raw.side_effect = _blocked_query
    bbox = {"min_lat": 50.0, "max_lat": 50.001, "min_lon": 14.0, "max_lon": 14.001}
    task_id = client.post("/api/fetch_area", json={**bbox, "name": "same"}).get_json()["task_id"]

    payload = _mapdata_bytes(tmp_path)
    upload = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(payload), "same.mapdata")},
        content_type="multipart/form-data",
    )
    assert upload.get_json()["filename"] == "same_1.mapdata"
    release.set()
    assert _poll_fetch(client, task_id)["result"]["filename"] == "same.mapdata"
    assert (tmp_path / "same_1.mapdata").read_bytes() == payload
    assert viewer_files._reserved_paths == set()


def test_fetch_area_keeps_a_map_another_process_wrote_meanwhile(app_client, mock_overpass_client):
    client, tmp_path = app_client
    release = threading.Event()
    canned = mock_overpass_client.query_raw.return_value

    def _blocked_query(*args, **kwargs):
        release.wait(5)
        return canned

    mock_overpass_client.query_raw.side_effect = _blocked_query
    bbox = {"min_lat": 50.0, "max_lat": 50.001, "min_lon": 14.0, "max_lon": 14.001}
    task_id = client.post("/api/fetch_area", json={**bbox, "name": "park"}).get_json()["task_id"]
    # A second process (create_mapdata, another viewer) does not see the reservation.
    (tmp_path / "park.mapdata").write_text("other process")
    release.set()
    assert _poll_fetch(client, task_id)["result"]["filename"] == "park_1.mapdata"
    assert (tmp_path / "park.mapdata").read_text() == "other process"
    assert MapData.load(str(tmp_path / "park_1.mapdata"))
    assert not list(tmp_path.glob("*.tmp"))


def test_upload_mapdata_keeps_a_map_another_process_wrote_meanwhile(app_client):
    client, tmp_path = app_client
    payload = _mapdata_bytes(tmp_path)
    real_load = MapData.load

    def _load_while_another_process_saves(path):
        (tmp_path / "race.mapdata").write_text("other process")
        return real_load(path)

    with patch.object(viewer_files.MapData, "load", side_effect=_load_while_another_process_saves):
        resp = client.post(
            "/api/upload_mapdata",
            data={"file": (io.BytesIO(payload), "race.mapdata")},
            content_type="multipart/form-data",
        )
    assert resp.get_json()["filename"] == "race_1.mapdata"
    assert (tmp_path / "race.mapdata").read_text() == "other process"
    assert (tmp_path / "race_1.mapdata").read_bytes() == payload
    assert not list(tmp_path.glob("*.tmp"))


def test_upload_gpx_does_not_overwrite_an_existing_map(app_client, mock_overpass_client):
    client, tmp_path = app_client
    (tmp_path / "trk.mapdata").write_text("old")
    gpx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">\n'
        '  <wpt lat="50.0" lon="14.0"/>\n'
        '  <wpt lat="50.001" lon="14.001"/>\n'
        "</gpx>"
    )
    data = {"file": (io.BytesIO(gpx.encode()), "trk.gpx")}
    resp = client.post("/api/upload_gpx", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert resp.get_json()["filename"] == "trk_1.mapdata"
    assert (tmp_path / "trk.mapdata").read_text() == "old"
    # the OSM response cache lands beside the map, not in the server's working directory
    assert (tmp_path / "trk_1.osm_cache.json").is_file()
    assert not Path("trk.osm_cache.json").exists()


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        ({"return_value": None}, "Overpass API unavailable"),
        ({"side_effect": RuntimeError("boom")}, "Internal server error"),
    ],
)
def test_a_failed_fetch_leaves_nothing_behind(
    app_client, mock_overpass_client, monkeypatch, answer, error
):
    client, tmp_path = app_client
    threads = []
    real_thread = threading.Thread

    def recorded_thread(*args, **kwargs):
        threads.append(real_thread(*args, **kwargs))
        return threads[-1]

    monkeypatch.setattr(viewer_files.threading, "Thread", recorded_thread)
    canned = mock_overpass_client.query_raw.return_value
    mock_overpass_client.query_raw.configure_mock(**answer)
    bbox = {"min_lat": 50.0, "max_lat": 50.001, "min_lon": 14.0, "max_lon": 14.001}
    # Holding one slot leaves the failing fetch the last one.
    assert viewer_files._overpass_slots.acquire(blocking=False)
    try:
        task_id = client.post("/api/fetch_area", json={**bbox, "name": "f"}).json["task_id"]
        threads[0].join(5)
        task = client.get(f"/api/fetch_area/{task_id}").get_json()
        assert task["status"] == "failed"
        assert error in task["error"]
        assert list(tmp_path.iterdir()) == []
        assert viewer_files._reserved_paths == set()

        mock_overpass_client.query_raw.configure_mock(side_effect=None, return_value=canned)
        resp = client.post("/api/fetch_area", json={**bbox, "name": "f"})
        assert resp.status_code == 200, "the failed fetch gave its Overpass slot back"
        threads[1].join(5)
    finally:
        viewer_files._overpass_slots.release()
    assert _poll_fetch(client, resp.get_json()["task_id"])["result"]["filename"] == "f.mapdata"


def test_upload_gpx_answers_503_when_overpass_is_down(app_client, mock_overpass_client):
    client, tmp_path = app_client
    mock_overpass_client.query_raw.return_value = None
    data = {"file": (io.BytesIO(_TWO_WPT_GPX.encode()), "trk.gpx")}
    resp = client.post("/api/upload_gpx", data=data, content_type="multipart/form-data")
    assert resp.status_code == 503
    assert "Overpass" in resp.get_json()["error"]
    assert not list(tmp_path.glob("*.mapdata*"))
    assert viewer_files._reserved_paths == set()


def test_upload_gpx_answers_500_when_parsing_fails(app_client, mock_overpass_client, monkeypatch):
    client, tmp_path = app_client
    monkeypatch.setattr(MapData, "run_parse", lambda self: 1)
    data = {"file": (io.BytesIO(_TWO_WPT_GPX.encode()), "trk.gpx")}
    resp = client.post("/api/upload_gpx", data=data, content_type="multipart/form-data")
    assert resp.status_code == 500
    assert resp.get_json()["error"] == "Parsing failed"
    assert not list(tmp_path.glob("*.mapdata*"))


# ── native export ────────────────────────────────────────────────────────────


def test_export_native_missing_param(app_client):
    client, _ = app_client
    assert client.get("/api/export").status_code == 400


def test_merged_mapdata_leaves_the_cached_map_untouched(tmp_path):
    for src in STROMOVKA_FIXTURE.parent.glob("stromovka.*"):
        shutil.copy(src, tmp_path / src.name)
    app = create_app(data_dir=str(tmp_path))
    store_path = tmp_path / "stromovka.annotations.json"
    store = json.loads(store_path.read_text())
    with app.test_request_context():
        base = load_mapdata_cached(str(tmp_path / "stromovka.mapdata"))
        victim = next(w for w in base.footways_list if w.id == 33898716)
        store["tag_overrides"] = {str(victim.id): {"highway": "steps"}}
        store_path.write_text(json.dumps(store))

        def snapshot():
            return list(base.footways_list), dict(base.nodes_cache), dict(victim.tags)

        before = snapshot()
        merged, _ = get_merged_mapdata("stromovka.mapdata")

    assert snapshot() == before
    assert len(merged.footways_list) < len(base.footways_list)  # the deleted ways are gone
    assert any(w.tags.get("highway") == "steps" for w in merged.roads_list + merged.footways_list)


def test_export_native_not_found(app_client):
    client, _ = app_client
    assert client.get("/api/export?file=missing.mapdata").status_code == 404


def test_export_native_success(app_client_with_file):
    client, _, filename = app_client_with_file
    resp = client.get(f"/api/export?file={filename}")
    assert resp.status_code == 200
    assert resp.headers["Content-Type"].startswith("application/json")
    disposition = resp.headers["Content-Disposition"]
    assert "attachment" in disposition
    assert "test.exported.mapdata" in disposition
    data = json.loads(resp.get_data(as_text=True))
    assert data["metadata"]["zone_number"] == 33
    assert len(data["footways"]) == 1
    assert data["footways"][0]["id"] == 1
    assert data["footways"][0]["tags"] == {"highway": "footway"}


def test_an_exported_split_way_stays_editable_after_a_reupload(app_client_3node):
    client, _, filename = app_client_3node
    added = client.post(
        f"/api/way_node?file={filename}&way_id=2",
        json={"after_node_id": 202, "lat": 50.0006, "lon": 14.0006},
    ).get_json()["id"]
    detached = _split_at_202(client, filename)

    exported = client.get(f"/api/export?file={filename}").data
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(exported), "re.mapdata")},
        content_type="multipart/form-data",
    )
    re_file = resp.get_json()["filename"]
    segments = {tuple(w["nodes"]): w["id"] for w in json.loads(exported)["footways"]}
    assert set(segments) == {(201, 202), (detached, added, 203)}
    assert all(isinstance(i, int) and i < 0 for i in segments.values())
    seg = segments[(detached, added, 203)]

    assert client.get(f"/api/ways/{seg}?file={re_file}").status_code == 200
    assert [n["id"] for n in _way_nodes(client, re_file, seg)] == [detached, added, 203]
    _move_node(client, re_file, seg, 203, 50.0009, 14.0009)
    resp = client.post(f"/api/ways/split?file={re_file}", json={"way_id": seg, "node_id": added})
    assert len(resp.get_json()["segments"]) == 2
    assert client.delete(f"/api/ways/{seg}:0?file={re_file}", json={}).status_code == 204
    way_ids = [i for i in _mapdata_way_ids(client, re_file) if i is not None]
    assert sorted(map(str, way_ids)) == sorted([str(segments[(201, 202)]), f"{seg}:1"])


def test_an_exported_split_stays_a_split_for_the_graph_planner(app_client_3node):
    """The renumbered segments are not drawn paths whose loose ends get spliced on."""
    client, _, filename = app_client_3node
    _split_at_202(client, filename)
    exported = client.get(f"/api/export?file={filename}").data
    assert {w["tags"].get("split_of") for w in json.loads(exported)["footways"]} == {"2"}
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(exported), "re.mapdata")},
        content_type="multipart/form-data",
    )
    re_file = resp.get_json()["filename"]

    ends = [[n["lat"], n["lon"]] for n in _way_nodes(client, filename, 2)[::2]]
    for f in (filename, re_file):
        body = {"points": ends, "file": f, "algorithm": "graph"}
        data = client.post("/api/create_replan", json=body).get_json()
        assert (data["retrieveNum"], data.get("reason")) == (1, "unreachable"), f


def test_export_renumbers_only_split_segments(app_client_3node):
    """An older map's string way ID (a merged relation chain) is not a split segment."""
    client, tmp_path, filename = app_client_3node
    path = tmp_path / filename
    data = json.loads(path.read_text())
    data["footways"].append({**data["footways"][0], "id": "-1", "nodes": [203, 201]})
    path.write_text(json.dumps(data))
    _split_at_202(client, filename)

    exported = json.loads(client.get(f"/api/export?file={filename}").data)

    assert sorted(map(str, (w["id"] for w in exported["footways"]))) == ["-1", "-2", "-3"]
    assert next(w for w in exported["footways"] if w["id"] == "-1")["nodes"] == [203, 201]


# ── wormhole ─────────────────────────────────────────────────────────────────


def test_create_wormhole_returns_code_and_transfer_id(app_client):
    client, _ = app_client
    with (
        patch.object(
            viewer_sharing.wormhole_manager,
            "create_transfer",
            return_value="tid-1",
        ) as mock_create,
        patch.object(
            viewer_sharing.wormhole_manager,
            "get_transfer_code",
            return_value="7-crossover-clockwork",
        ),
    ):
        resp = client.post("/api/create_wormhole", json={"gpx": "<gpx></gpx>"})
    assert resp.status_code == 200
    assert resp.get_json() == {
        "success": True,
        "code": "7-crossover-clockwork",
        "transfer_id": "tid-1",
    }
    mock_create.assert_called_once_with("<gpx></gpx>")


def test_create_wormhole_missing_gpx_rejected(app_client):
    client, _ = app_client
    with patch.object(viewer_sharing.wormhole_manager, "create_transfer") as mock_create:
        resp = client.post("/api/create_wormhole", json={})
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "No GPX data provided"}
    mock_create.assert_not_called()


def test_create_wormhole_code_timeout_cancels_transfer(app_client):
    client, _ = app_client
    with (
        patch.object(viewer_sharing.wormhole_manager, "create_transfer", return_value="tid-2"),
        patch.object(viewer_sharing.wormhole_manager, "get_transfer_code", return_value=None),
        patch.object(
            viewer_sharing.wormhole_manager,
            "cancel_transfer",
            return_value=(True, "Transfer cancelled"),
        ) as mock_cancel,
    ):
        resp = client.post("/api/create_wormhole", json={"gpx": "<gpx></gpx>"})
    assert resp.status_code == 500
    assert resp.get_json() == {"error": "Failed to capture wormhole code in time"}
    mock_cancel.assert_called_once_with("tid-2")


def test_create_wormhole_reports_an_early_exit_at_once(app_client):
    client, _ = app_client
    process = MagicMock(pid=1)

    def _output():
        time.sleep(0.2)  # a real process takes a moment to start, so the request is waiting
        yield "ERROR: Could not connect to relay\n"

    process.stdout = _output()
    process.wait.return_value = 1
    process.poll.return_value = 1
    with patch.object(viewer_sharing.subprocess, "Popen", return_value=process):
        start = time.time()
        resp = client.post("/api/create_wormhole", json={"gpx": "<gpx></gpx>"})
    assert time.time() - start < 5
    assert resp.status_code == 500
    assert "Could not connect to relay" in resp.get_json()["error"]
    assert viewer_sharing.wormhole_manager.active_transfers == {}


def test_cancel_transfer_survives_a_concurrent_cleanup():
    class _PoppedAfterCheck(dict):
        def __contains__(self, key):
            return True  # the capture thread pops the entry right after this check

    manager = viewer_sharing.WormholeManager()
    manager.active_transfers = _PoppedAfterCheck()
    assert manager.cancel_transfer("tid") == (False, "Invalid or unknown transfer ID")


def test_cancel_wormhole_unknown_transfer(app_client):
    client, _ = app_client
    resp = client.post("/api/cancel_wormhole", json={"transfer_id": "does-not-exist"})
    assert resp.status_code == 404
    assert resp.get_json() == {"error": "Invalid or unknown transfer ID"}


def test_get_transfer_code_wakes_up_on_event_instead_of_polling():
    manager = viewer_sharing.WormholeManager()
    ready = threading.Event()
    manager.active_transfers["tid"] = {"code": None, "code_ready": ready}

    def _capture():
        time.sleep(0.05)
        manager.active_transfers["tid"]["code"] = "1-abc-def"
        ready.set()

    threading.Thread(target=_capture).start()
    start = time.time()
    code = manager.get_transfer_code("tid", timeout=5)
    elapsed = time.time() - start

    assert code == "1-abc-def"
    assert elapsed < 1.0  # woken by the event, not stuck waiting out the timeout


def test_wormhole_waits_long_for_the_receiver_then_kills_quietly(caplog):
    manager = viewer_sharing.WormholeManager()
    process = MagicMock()
    process.stdout = iter(["Wormhole code is: 7-crossover-clockwork\n"])
    process.wait.side_effect = subprocess.TimeoutExpired("wormhole", 600)
    process.poll.return_value = None
    temp_dir = MagicMock()
    manager.active_transfers["tid"] = {
        "process": process,
        "temp_dir": temp_dir,
        "code": None,
        "code_ready": threading.Event(),
    }

    caplog.clear()  # the constructor warns when wormhole isn't installed
    with caplog.at_level("INFO", logger=viewer_sharing.logger.name):
        manager._capture_wormhole_code_thread("tid")

    process.wait.assert_called_once_with(timeout=600)
    process.kill.assert_called_once()
    temp_dir.cleanup.assert_called_once()
    assert "tid" not in manager.active_transfers
    assert not [r for r in caplog.records if r.levelno > logging.INFO]


# ── non-JSON / empty bodies on JSON endpoints ────────────────────────────────


@pytest.mark.parametrize(
    "endpoint",
    ["/api/cancel_replan", "/api/create_wormhole", "/api/cancel_wormhole"],
)
def test_json_endpoints_reject_missing_content_type(app_client, endpoint):
    client, _ = app_client
    # No Content-Type header at all.
    resp = client.post(endpoint, data="transfer_id=x")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


@pytest.mark.parametrize(
    "endpoint",
    ["/api/cancel_replan", "/api/create_wormhole", "/api/cancel_wormhole"],
)
def test_json_endpoints_reject_empty_json_body(app_client, endpoint):
    client, _ = app_client
    # Correct content type but an empty body.
    resp = client.post(endpoint, data="", content_type="application/json")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


@pytest.mark.parametrize(
    ("method", "url"), [("delete", "/api/ways/1"), ("put", "/api/ways/1/hide")]
)
def test_optional_json_body_may_be_empty(app_client_with_file, method, url):
    client, tmp_path, filename = app_client_with_file
    assert getattr(client, method)(f"{url}?file={filename}").status_code == 204
    resp = getattr(client, method)(
        f"{url}?file={filename}", data="{", content_type="application/json"
    )
    assert resp.status_code == 400
    store = json.loads((tmp_path / "test.annotations.json").read_text())
    [entry] = store.get("deleted_ways", []) + store.get("hidden_ways", [])
    assert entry == {"id": 1, "category": "unknown", "label": ""}


def test_cancel_replan_with_transfer_id_succeeds(app_client):
    client, _ = app_client
    with patch.object(viewer_planning, "cancel_replan_backend") as mock_cancel:
        resp = client.post("/api/cancel_replan", json={"transfer_id": "tid-9"})
    assert resp.status_code == 200
    assert resp.get_json() == {"success": True}
    mock_cancel.assert_called_once_with("tid-9")


def test_cancel_replan_missing_transfer_id_rejected(app_client):
    client, _ = app_client
    with patch.object(viewer_planning, "cancel_replan_backend") as mock_cancel:
        resp = client.post("/api/cancel_replan", json={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()
    mock_cancel.assert_not_called()


# ── annotated paths create crossroads ─────────────────────────────────────────


def _post_path_annotation(client, filename, coords_lonlat):
    body = {
        "type": "path",
        "geometry": {"type": "LineString", "coordinates": coords_lonlat},
        "properties": {"highway": "footway", "width": 1.5},
    }
    resp = client.post(
        f"/api/annotations?file={filename}",
        data=json.dumps(body),
        content_type="application/json",
    )
    assert resp.status_code == 201


def test_annotated_path_crossing_footway_creates_crossroad(app_client_with_file):
    client, _, filename = app_client_with_file
    # The fixture footway runs from (e, n) to (e+50, n+50); draw a path across it.
    e, n, zn, zl = utm.from_latlon(50.0, 14.0)
    a = utm.to_latlon(e + 50, n, zn, zl)
    b = utm.to_latlon(e, n + 50, zn, zl)
    _post_path_annotation(client, filename, [[a[1], a[0]], [b[1], b[0]]])

    resp = client.get(f"/api/export?file={filename}")
    assert resp.status_code == 200
    crossroads = resp.get_json()["crossroads"]
    assert len(crossroads) == 1
    assert crossroads[0]["tags"]["type"] == "annotation_intersection"


def test_annotated_path_touching_footway_creates_crossroad(app_client_with_file):
    client, _, filename = app_client_with_file
    # T-junction: the annotated path ends 0.5 m from the footway's midpoint.
    e, n, zn, zl = utm.from_latlon(50.0, 14.0)
    end = utm.to_latlon(e + 25 + 0.35, n + 25 - 0.35, zn, zl)
    far = utm.to_latlon(e + 60, n - 10, zn, zl)
    _post_path_annotation(client, filename, [[far[1], far[0]], [end[1], end[0]]])

    resp = client.get(f"/api/export?file={filename}")
    assert len(resp.get_json()["crossroads"]) == 1


def test_annotated_path_far_from_footway_creates_no_crossroad(app_client_with_file):
    client, _, filename = app_client_with_file
    e, n, zn, zl = utm.from_latlon(50.0, 14.0)
    a = utm.to_latlon(e + 200, n, zn, zl)
    b = utm.to_latlon(e + 250, n + 50, zn, zl)
    _post_path_annotation(client, filename, [[a[1], a[0]], [b[1], b[0]]])

    resp = client.get(f"/api/export?file={filename}")
    assert resp.get_json()["crossroads"] == []


# ── /api/mapdata caching ──────────────────────────────────────────────────────


def _count_parse_intersections(monkeypatch):
    """Count ``parse_intersections`` calls -- the expensive half of a rebuild."""
    calls = []
    original = MapData.parse_intersections

    def counting(self, ways_dict):
        calls.append(ways_dict)
        return original(self, ways_dict)

    monkeypatch.setattr(MapData, "parse_intersections", counting)
    return calls


def test_mapdata_repeat_request_serves_the_cached_document(app_client_3node, monkeypatch):
    client, _, filename = app_client_3node
    # With an edit recorded, a rebuild recomputes the crossroads; that is what
    # the second request must not pay for again.
    client.post(f"/api/ways/split?file={filename}", json={"way_id": 2, "node_id": 202})
    calls = _count_parse_intersections(monkeypatch)

    first = client.get(f"/api/mapdata?file={filename}")
    second = client.get(f"/api/mapdata?file={filename}")

    assert first.status_code == second.status_code == 200
    assert first.get_data() == second.get_data()
    assert first.headers["ETag"] == second.headers["ETag"]
    assert len(calls) == 1


def test_mapdata_cache_invalidated_by_an_edit(app_client_3node, monkeypatch):
    client, _, filename = app_client_3node
    assert 2 in _mapdata_way_ids(client, filename)
    calls = _count_parse_intersections(monkeypatch)

    client.delete(f"/api/ways/2?file={filename}", json={})
    assert 2 not in _mapdata_way_ids(client, filename)
    assert len(calls) == 1  # rebuilt, not served from the pre-delete entry

    client.put(f"/api/ways/2/restore?file={filename}", json={})
    assert 2 in _mapdata_way_ids(client, filename)


def test_mapdata_cache_invalidated_by_a_tag_override(app_client_3node):
    client, _, filename = app_client_3node
    assert _mapdata_way_ids(client, filename)  # prime the cache

    client.put(f"/api/ways/2/tags?file={filename}", json={"tags": {"highway": "track"}})

    feats = client.get(f"/api/mapdata?file={filename}").get_json()["features"]
    way = next(f for f in feats if f["properties"].get("id") == 2)
    assert way["properties"]["tags"]["highway"] == "track"


def test_mapdata_cache_invalidated_by_map_file_rewrite(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    assert 1 in _mapdata_way_ids(client, filename)

    _make_mapdata_3node(tmp_path / filename)  # same name, different map

    ids = _mapdata_way_ids(client, filename)
    assert 2 in ids
    assert 1 not in ids


def test_file_signature_catches_a_rewrite_that_kept_its_mtime(tmp_path):
    # A coarse filesystem timestamp clock can hand a quick rewrite the mtime the
    # file already had; the size and inode in the signature are what catch it.
    path = tmp_path / "map.bin"
    path.write_bytes(b"one")
    before, stat_before = _file_signature(str(path)), path.stat()

    path.write_bytes(b"another")
    os.utime(path, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))

    assert _file_signature(str(path)) != before


def test_mapdata_etag_serves_304_until_an_edit(app_client_3node):
    client, _, filename = app_client_3node
    etag = client.get(f"/api/mapdata?file={filename}").headers["ETag"]
    assert etag

    unchanged = client.get(f"/api/mapdata?file={filename}", headers={"If-None-Match": etag})
    assert unchanged.status_code == 304
    assert unchanged.get_data() == b""

    client.delete(f"/api/ways/2?file={filename}", json={})
    edited = client.get(f"/api/mapdata?file={filename}", headers={"If-None-Match": etag})
    assert edited.status_code == 200
    assert edited.headers["ETag"] != etag
    assert 2 not in [f["properties"].get("id") for f in edited.get_json()["features"]]


def test_mapdata_etag_from_another_process_is_not_honoured(app_client_3node, monkeypatch):
    client, _, filename = app_client_3node
    etag = client.get(f"/api/mapdata?file={filename}").headers["ETag"]

    # A restarted (possibly upgraded) viewer: fresh salt, empty cache.
    monkeypatch.setattr(viewer_cache, "_ETAG_SALT", "new-process", raising=False)
    monkeypatch.setattr(viewer_cache, "_geojson_cache", type(viewer_cache._geojson_cache)())
    resp = client.get(f"/api/mapdata?file={filename}", headers={"If-None-Match": etag})
    assert resp.status_code == 200
    assert resp.headers["ETag"] != etag


# ── unreadable annotation store ──────────────────────────────────────────────


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]", b"\xff\xfe", b"null"])
def test_unreadable_store_is_moved_aside_not_overwritten(app_client_with_file, content):
    client, tmp_path, filename = app_client_with_file
    ann_path = tmp_path / "test.annotations.json"
    ann_path.write_bytes(content)

    resp = client.delete(f"/api/ways/1?file={filename}", json={})
    assert resp.status_code == 409
    assert "error" in resp.get_json()
    backups = list(tmp_path.glob("test.annotations.json.corrupt-*"))
    assert [b.read_bytes() for b in backups] == [content]
    assert not ann_path.exists()

    # The next edit starts a fresh store and leaves the backup alone.
    assert client.delete(f"/api/ways/1?file={filename}", json={}).status_code == 204
    assert json.loads(ann_path.read_text())["deleted_ways"][0]["id"] == 1
    assert backups[0].read_bytes() == content


def test_unreadable_store_on_read_is_409(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    for url in (f"/api/annotations?file={filename}", f"/api/mapdata?file={filename}"):
        (tmp_path / "test.annotations.json").write_text("{not json")
        assert client.get(url).status_code == 409
    assert len(list(tmp_path.glob("test.annotations.json.corrupt-*"))) == 2


# ── bad input never reaches the annotation store ─────────────────────────────

_SEED_STORE = '{"version": 1, "annotations": [], "deleted_ways": [{"id": 99}]}'


@pytest.fixture
def seeded_store(app_client_with_file):
    """A client plus a store file whose bytes every rejected request must leave alone."""
    client, tmp_path, filename = app_client_with_file
    ann_path = tmp_path / "test.annotations.json"
    ann_path.write_text(_SEED_STORE)
    yield client, filename
    assert ann_path.read_text() == _SEED_STORE
    assert client.get(f"/api/mapdata?file={filename}").status_code == 200


@pytest.mark.parametrize(
    "nodes",
    [
        [{"id": "abc", "lat": 50.0, "lon": 14.0}],
        [{"id": 101, "lat": "x", "lon": 14.0}],
        [{"id": 101, "lat": 95.0, "lon": 14.0}],
        [{"id": 101, "lat": 50.0}],
        [{"id": 1.5, "lat": 50.0, "lon": 14.0}],
        [{"id": 101, "lat": 50.0, "lon": 14.0}, {"id": 102, "lat": None, "lon": 14.0}],
        [5],
    ],
)
def test_move_rejects_bad_nodes(seeded_store, nodes):
    client, filename = seeded_store
    resp = client.put(f"/api/way_nodes/move?file={filename}&way_id=1", json={"nodes": nodes})
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "body",
    [
        {"after_node_id": 101, "lat": "x", "lon": 14.0},
        {"after_node_id": 101, "lat": 50.0, "lon": 200.0},
        {"after_node_id": 101, "lat": True, "lon": 14.0},
        {"after_node_id": "abc", "lat": 50.0, "lon": 14.0},
    ],
)
def test_add_node_rejects_bad_body(seeded_store, body):
    client, filename = seeded_store
    assert client.post(f"/api/way_node?file={filename}&way_id=1", json=body).status_code == 400


_NODE_BODY = {"after_node_id": 101, "lat": 50.0, "lon": 14.0}
_MOVE_BODY = {"nodes": [{"id": 101, "lat": 50.0, "lon": 14.0}]}


@pytest.mark.parametrize(
    ("method", "url", "body", "status"),
    [
        # Way 1 is the two-node footway [101, 102]; the map has no way 99 or node 999.
        ("post", "/api/ways/split", {"way_id": 99, "node_id": 101}, 404),
        ("post", "/api/ways/split", {"way_id": 1, "node_id": 999}, 400),
        ("post", "/api/ways/split", {"way_id": 1, "node_id": 101}, 400),  # an end, not interior
        ("post", "/api/way_node?way_id=99", _NODE_BODY, 404),
        ("post", "/api/way_node?way_id=1", {**_NODE_BODY, "after_node_id": 999}, 400),
        ("put", "/api/way_nodes/move?way_id=99", _MOVE_BODY, 404),
        (
            "put",
            "/api/way_nodes/move?way_id=1",
            {"nodes": [{"id": 999, "lat": 50.0, "lon": 14.0}]},
            400,
        ),
    ],
)
def test_way_edits_reject_unknown_ways_and_nodes(seeded_store, method, url, body, status):
    client, filename = seeded_store
    sep = "&" if "?" in url else "?"
    resp = getattr(client, method)(f"{url}{sep}file={filename}", json=body)
    assert resp.status_code == status


def test_move_point_barrier_by_its_own_id(tmp_path):
    # A way without nodes is listed (and so moved) under its own ID, see get_way_nodes.
    e, n, zn, zl = utm.from_latlon(50.0, 14.0)
    md = MapData([np.array([[e, n], [e + 100, n + 100]]), int(zn), zl], coords_type="array")
    md.barriers_list.append(
        Way(id=2, nodes=[], tags={"barrier": "block"}, line=box(e, n, e + 1, n + 1))
    )
    md.save(str(tmp_path / "block.mapdata"))
    client = create_app(data_dir=str(tmp_path)).test_client()

    nodes = client.get("/api/way_nodes?file=block.mapdata&way_id=2").get_json()["nodes"]
    assert [nd["id"] for nd in nodes] == [2]
    resp = client.put(
        "/api/way_nodes/move?file=block.mapdata&way_id=2",
        json={"nodes": [{"id": 2, "lat": 50.0001, "lon": 14.0001}]},
    )
    assert resp.status_code == 204


@pytest.mark.parametrize(
    "body",
    [
        {"geometry": "x"},
        {"geometry": {"type": "LineString", "coordinates": [[14.0, 50.0]]}},
        {"geometry": {"type": "Polygon", "coordinates": "x"}},
        {"geometry": {"type": "LineString", "coordinates": [[14.0, 95.0], [14.0, 96.0]]}},
        {"geometry": _LINE, "properties": []},
        {"geometry": _LINE, "properties": {"width": "abc"}},
        {"geometry": _LINE, "properties": {"width": -1}},
        {"geometry": _LINE, "type": ["path"]},
    ],
)
def test_annotation_rejects_bad_body(seeded_store, body):
    client, filename = seeded_store
    assert client.post(f"/api/annotations?file={filename}", json=body).status_code == 400


def test_annotation_update_rejects_bad_geometry(app_client_with_file):
    client, tmp_path, filename = app_client_with_file
    ann = client.post(f"/api/annotations?file={filename}", json={"geometry": _LINE}).get_json()
    before = (tmp_path / "test.annotations.json").read_text()
    resp = client.put(
        f"/api/annotations/{ann['id']}?file={filename}",
        json={"geometry": {"type": "LineString", "coordinates": [[14.0, 50.0]]}},
    )
    assert resp.status_code == 400
    assert (tmp_path / "test.annotations.json").read_text() == before


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("post", "/api/ways/split", {"way_id": 4242, "node_id": 101}),
        ("post", "/api/ways/split", {"way_id": 1.0, "node_id": 101}),
        ("delete", "/api/ways/1", [1]),
        ("put", "/api/ways/1/tags", ["highway"]),
        ("put", "/api/ways/1/tags", {"tags": {"highway": ["footway"]}}),
        ("put", "/api/ways/abc/hide", {}),
        ("delete", "/api/ways/1:-1", {}),
        ("put", "/api/ways/1:x/restore", {}),
    ],
)
def test_way_edits_reject_bad_ids_and_bodies(seeded_store, method, url, body):
    client, filename = seeded_store
    resp = getattr(client, method)(f"{url}?file={filename}", json=body)
    assert resp.status_code in (400, 404)


def test_get_way_rejects_negative_segment(app_client_with_file):
    client, _, filename = app_client_with_file
    assert client.get(f"/api/ways/1:-1?file={filename}").status_code == 400
    assert client.get(f"/api/way_nodes?file={filename}&way_id=1:-1").status_code == 400


def test_upload_gpx_rejects_bad_options(app_client):
    client, _ = app_client
    for options in ("{not json", "[1]"):
        data = {"file": (io.BytesIO(b"<gpx/>"), "t.gpx"), "options": options}
        resp = client.post("/api/upload_gpx", data=data, content_type="multipart/form-data")
        assert resp.status_code == 400


_BAD_PARSE_OPTIONS = [
    {"grid_margin": -1},
    {"grid_margin": True},
    {"obstacle_radius": "2"},
    {"obstacle_radius": -0.5},
    {"obstacle_radius": 0},
    {"buffer_widths": {"footway": 0}},
    {"buffer_widths": [7, 3, 2]},
    {"buffer_widths": {"road": "7"}},
    {"buffer_widths": {"river": 4}},
]
_SMALL_BOX = {"min_lat": 50.0, "max_lat": 50.001, "min_lon": 14.0, "max_lon": 14.001}


@pytest.mark.parametrize("options", _BAD_PARSE_OPTIONS)
def test_fetch_area_rejects_bad_parse_options(app_client, mock_overpass_client, options):
    client, _ = app_client
    resp = client.post("/api/fetch_area", json={**_SMALL_BOX, "name": "x", **options})
    assert resp.status_code == 400
    assert "error" in resp.get_json()
    mock_overpass_client.query_raw.assert_not_called()


@pytest.mark.parametrize("options", _BAD_PARSE_OPTIONS)
def test_upload_gpx_rejects_bad_parse_options(app_client, mock_overpass_client, options):
    client, tmp_path = app_client
    data = {"file": (io.BytesIO(_TWO_WPT_GPX.encode()), "t.gpx"), "options": json.dumps(options)}
    resp = client.post("/api/upload_gpx", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "error" in resp.get_json()
    assert not list(tmp_path.glob("*.mapdata"))


def test_fetch_area_takes_zero_and_null_parse_options(
    app_client, mock_overpass_client, monkeypatch
):
    client, _ = app_client
    seen = {}
    real_mapdata = viewer_files.MapData

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_mapdata(*args, **kwargs)

    monkeypatch.setattr(viewer_files, "MapData", spy)
    options = {"grid_margin": 0, "obstacle_radius": None, "buffer_widths": {"barrier": 0.5}}
    resp = client.post("/api/fetch_area", json={**_SMALL_BOX, "name": "zero", **options})
    assert resp.status_code == 200
    assert _poll_fetch(client, resp.get_json()["task_id"])["status"] == "done"
    assert seen["grid_margin"] == 0
    assert seen["obstacle_radius"] is None
    assert seen["buffer_widths"] == {"barrier": 0.5}


# ── error contract ───────────────────────────────────────────────────────────


def test_errors_are_json(app_client_with_file):
    client, _, filename = app_client_with_file
    for resp in (
        client.get("/api/ways/9999?file=" + filename),  # abort() in a route
        client.get("/api/mapdata"),  # missing parameter
        client.get("/api/no_such_endpoint"),  # routing 404
        client.get(f"/api/qr?lat=x&lon=14&file={filename}"),
    ):
        assert resp.status_code in (400, 404)
        assert resp.is_json
        assert set(resp.get_json()) == {"error"}

    resp = client.delete("/api/files")
    assert resp.status_code == 405
    assert resp.get_json() == {"error": resp.get_json()["error"]}
    assert "GET" in resp.headers["Allow"]


def test_unhandled_exception_is_a_json_500(app_client_with_file):
    client, _, filename = app_client_with_file
    client.application.config["PROPAGATE_EXCEPTIONS"] = False  # TESTING re-raises otherwise
    with patch.object(viewer_files, "mapdata_to_geojson", side_effect=RuntimeError("secret")):
        resp = client.get(f"/api/mapdata?file={filename}")
    assert resp.status_code == 500
    assert "secret" not in resp.get_json()["error"]


# ── split ids ────────────────────────────────────────────────────────────────


def _way_features(client, filename, way_id):
    features = client.get(f"/api/mapdata?file={filename}").get_json()["features"]
    return [f for f in features if str(f["properties"].get("id")).split(":")[0] == str(way_id)]


def test_tag_override_applies_to_split_segments(app_client_3node):
    client, _, filename = app_client_3node
    client.post(f"/api/ways/split?file={filename}", json={"way_id": 2, "node_id": 202})
    resp = client.put(f"/api/ways/2:0/tags?file={filename}", json={"tags": {"highway": "service"}})
    assert resp.status_code == 204
    segments = _way_features(client, filename, 2)
    assert len(segments) == 2
    for f in segments:
        assert f["properties"]["tags"]["highway"] == "service"
        assert f["properties"]["category"] == "road"


def test_tag_delete_by_segment_id_removes_the_override(app_client_3node):
    client, tmp_path, filename = app_client_3node
    client.post(f"/api/ways/split?file={filename}", json={"way_id": 2, "node_id": 202})
    client.put(f"/api/ways/2:1/tags?file={filename}", json={"tags": {"highway": "service"}})
    assert client.delete(f"/api/ways/2:1/tags?file={filename}").status_code == 204
    store = json.loads((tmp_path / "three.annotations.json").read_text())
    assert store["tag_overrides"] == {}
    assert not [e for e in store["change_log"] if e["type"] == "tag"]


def test_deleting_an_added_node_keeps_the_one_added_after_it(app_client_with_file):
    client, _, filename = app_client_with_file
    url = f"/api/way_node?file={filename}&way_id=1"
    a = client.post(url, json={"after_node_id": 101, "lat": 50.0001, "lon": 14.0001}).get_json()
    b = client.post(url, json={"after_node_id": a["id"], "lat": 50.0002, "lon": 14.0002})
    b = b.get_json()
    assert client.delete(f"{url}&node_id={a['id']}").status_code == 204
    nodes = client.get(f"/api/way_nodes?file={filename}&way_id=1").get_json()["nodes"]
    assert [n["id"] for n in nodes] == [101, b["id"], 102]


def _exported_map_client(tmp_path):
    """Client on ``exported.mapdata``: way 1 with nodes 101, -5, 102 (-5 from an added node)."""
    e, n, zn, zl = utm.from_latlon(50.0, 14.0)
    md = MapData([np.array([[e, n], [e + 100, n + 100]]), int(zn), zl], coords_type="array")
    pts = {101: (e, n), -5: (e + 25, n + 25), 102: (e + 50, n + 50)}
    md.footways_list.append(
        Way(
            id=1,
            is_area=False,
            nodes=list(pts),
            tags={"highway": "footway"},
            line=LineString(list(pts.values())),
            in_out="",
        )
    )
    md.nodes_cache = {
        nid: dict(zip(("lat", "lon"), utm.to_latlon(x, y, int(zn), zl), strict=True), tags={})
        for nid, (x, y) in pts.items()
    }
    md.save(str(tmp_path / "exported.mapdata"))
    app = create_app(data_dir=str(tmp_path))
    app.config["TESTING"] = True
    return app.test_client()


def test_new_synthetic_node_ids_stay_below_the_maps_own(tmp_path):
    client = _exported_map_client(tmp_path)
    resp = client.post("/api/ways/split?file=exported.mapdata", json={"way_id": 1, "node_id": -5})
    assert resp.status_code == 200
    added = client.post(
        "/api/way_node?file=exported.mapdata&way_id=1",
        json={"after_node_id": 101, "lat": 50.0001, "lon": 14.0001},
    ).get_json()

    store = json.loads((tmp_path / "exported.annotations.json").read_text())
    assert store["detached_nodes"][0]["id"] == -6
    assert added["id"] == -7


def test_deleting_a_negative_map_node_of_an_exported_map(tmp_path):
    # -5 is a real node of the exported map, not one in added_nodes.
    client = _exported_map_client(tmp_path)
    url = "/api/way_node?file=exported.mapdata&way_id=1"
    assert client.delete(f"{url}&node_id=-5").status_code == 204
    nodes = client.get("/api/way_nodes?file=exported.mapdata&way_id=1").get_json()["nodes"]
    assert [n["id"] for n in nodes] == [101, 102]


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("put", "/api/way_nodes/move", {"nodes": [{"id": 1, "lat": 50.0001, "lon": 14.0001}]}),
        ("delete", "/api/way_node", None),
    ],
)
def test_node_edits_on_a_multipolygon_way_are_refused(tmp_path, method, url, body):
    e, n, zn, zl = utm.from_latlon(50.0, 14.0)
    md = MapData([np.array([[e, n], [e + 100, n + 100]]), int(zn), zl], coords_type="array")
    pts = {1: (e, n), 2: (e + 50, n), 3: (e + 50, n + 50), 4: (e, n + 50)}
    # A relation outer split in two by its courtyard.
    line = box(e, n, e + 50, n + 50).difference(box(e + 20, n - 1, e + 30, n + 51))
    md.barriers_list.append(
        Way(id=-1, nodes=[1, 2, 3, 4, 1], tags={"building": "yes"}, line=line, in_out="")
    )
    md.nodes_cache = {
        nid: dict(zip(("lat", "lon"), utm.to_latlon(x, y, int(zn), zl), strict=True), tags={})
        for nid, (x, y) in pts.items()
    }
    md.save(str(tmp_path / "mp.mapdata"))
    app = create_app(data_dir=str(tmp_path))
    app.config["TESTING"] = True
    client = app.test_client()

    resp = getattr(client, method)(f"{url}?file=mp.mapdata&way_id=-1&node_id=2", json=body)

    assert resp.status_code == 400
    assert "cannot be edited" in resp.get_json()["error"]
    assert not (tmp_path / "mp.annotations.json").exists()


# ── hardening ────────────────────────────────────────────────────────────────

_GPX = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">\n'
    '  <wpt lat="50.0" lon="14.0"/>\n'
    '  <wpt lat="50.001" lon="14.001"/>\n'
    "</gpx>"
)


def test_upload_mapdata_rejects_a_non_integer_node_id(app_client):
    client, tmp_path = app_client
    data = json.loads(_mapdata_bytes(tmp_path))
    data["footways"][0]["nodes"] = ["<img src=x onerror=alert(1)>", 102]
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (io.BytesIO(json.dumps(data).encode()), "xss.mapdata")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json() == {"error": "Invalid .mapdata file"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["upload_src"]


def test_upload_mapdata_validates_under_a_reserved_hidden_name(app_client):
    client, tmp_path = app_client
    real_load = MapData.load
    seen = {}

    def _load(path):
        seen["listed"] = list(tmp_path.glob("*.mapdata"))  # what /api/files would list
        seen["reserved"] = set(viewer_files._reserved_paths)
        return real_load(path)

    with patch.object(viewer_files.MapData, "load", side_effect=_load):
        resp = client.post(
            "/api/upload_mapdata",
            data={"file": (io.BytesIO(_mapdata_bytes(tmp_path)), "new.mapdata")},
            content_type="multipart/form-data",
        )
    assert resp.get_json()["filename"] == "new.mapdata"
    assert seen["listed"] == []  # not visible while it is still being validated
    assert seen["reserved"] == {tmp_path / "new.mapdata"}
    assert viewer_files._reserved_paths == set()
    assert not list(tmp_path.glob("*.tmp"))


def test_create_wormhole_caps_the_running_transfers(app_client):
    client, _ = app_client
    manager = viewer_sharing.WormholeManager()
    done = threading.Event()

    def _blocking_stdout():
        done.wait(5)
        yield from ()

    def _popen(*args, **kwargs):
        process = MagicMock()
        process.stdout = _blocking_stdout()
        return process

    with (
        patch.object(viewer_sharing, "wormhole_manager", manager),
        patch.object(viewer_sharing.subprocess, "Popen", side_effect=_popen),
        patch.object(manager, "get_transfer_code", return_value="1-a-b"),
    ):
        statuses = [
            client.post("/api/create_wormhole", json={"gpx": "<gpx/>"})
            for _ in range(viewer_sharing.MAX_ACTIVE_TRANSFERS + 1)
        ]
        done.set()
    assert [r.status_code for r in statuses] == [200] * viewer_sharing.MAX_ACTIVE_TRANSFERS + [429]
    assert "error" in statuses[-1].get_json()


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        ("/api/create_wormhole", {"gpx": ["<gpx/>"]}),
        ("/api/cancel_wormhole", {"transfer_id": ["x"]}),
        ("/api/cancel_replan", {"transfer_id": {"a": 1}}),
    ],
)
def test_json_endpoints_reject_non_string_ids(app_client, endpoint, body):
    client, _ = app_client
    resp = client.post(endpoint, json=body)
    assert resp.status_code == 400
    assert "must be a string" in resp.get_json()["error"]


def test_overpass_fetches_answer_429_when_both_slots_are_taken(app_client, mock_overpass_client):
    client, _ = app_client
    assert viewer_files._overpass_slots.acquire(blocking=False)
    assert viewer_files._overpass_slots.acquire(blocking=False)
    try:
        bbox = {"min_lat": 50.0, "max_lat": 50.001, "min_lon": 14.0, "max_lon": 14.001}
        fetch = client.post("/api/fetch_area", json={**bbox, "name": "busy"})
        gpx = client.post(
            "/api/upload_gpx",
            data={"file": (io.BytesIO(_GPX.encode()), "busy.gpx")},
            content_type="multipart/form-data",
        )
    finally:
        viewer_files._overpass_slots.release()
        viewer_files._overpass_slots.release()
    assert fetch.status_code == 429
    assert gpx.status_code == 429
    assert "error" in fetch.get_json()
    assert viewer_files._reserved_paths == set()
    mock_overpass_client.query_raw.assert_not_called()


def test_overpass_slots_are_released_after_each_fetch(app_client, mock_overpass_client):
    client, _ = app_client
    bbox = {"min_lat": 50.0, "max_lat": 50.001, "min_lon": 14.0, "max_lon": 14.001}
    for name in ("a", "b", "c"):
        task_id = client.post("/api/fetch_area", json={**bbox, "name": name}).get_json()["task_id"]
        assert _poll_fetch(client, task_id)["status"] == "done"
    for name in ("d", "e", "f"):
        data = {"file": (io.BytesIO(_GPX.encode()), f"{name}.gpx")}
        resp = client.post("/api/upload_gpx", data=data, content_type="multipart/form-data")
        assert resp.status_code == 200


def test_a_json_body_over_10_mb_is_413(app_client):
    client, _ = app_client
    body = json.dumps({"transfer_id": "x" * (10 * 1024 * 1024)})
    resp = client.post("/api/cancel_replan", data=body, content_type="application/json")
    assert resp.status_code == 413
    assert "error" in resp.get_json()


def test_a_multipart_upload_over_10_mb_is_not_413(app_client):
    client, _ = app_client
    big = io.BytesIO(b"x" * (11 * 1024 * 1024))
    resp = client.post(
        "/api/upload_mapdata",
        data={"file": (big, "big.mapdata")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400  # rejected as invalid content, not for its size


def test_the_werkzeug_log_filter_redacts_the_token():
    args = ("127.0.0.1", "GET /?file=a&access_token=sekret HTTP/1.1", "302", "-")
    record = logging.LogRecord("werkzeug", logging.INFO, "", 0, '%s - "%s" %s %s', args, None)
    assert _redact_token(record) is True
    assert "sekret" not in record.getMessage()
    assert "file=a&access_token=*** HTTP/1.1" in record.getMessage()


def test_responses_carry_the_security_headers(app_client):
    client, _ = app_client
    for resp in (client.get("/"), client.get("/api/does-not-exist")):
        for name, value in SECURITY_HEADERS.items():
            assert resp.headers[name] == value
    assert SECURITY_HEADERS["Content-Security-Policy"] == "frame-ancestors 'none'"


@pytest.mark.parametrize("path", ["/\\evil.example/x", "//evil.example/x", "/\\/evil.example"])
def test_the_token_strip_redirect_stays_on_site(app_client, monkeypatch, path):
    client, _ = app_client
    monkeypatch.setenv("MAP_DATA_ACCESS_TOKEN", "sekret")
    resp = client.get(path, query_string={"access_token": "sekret"})
    assert resp.status_code == 302
    location = unquote(resp.headers["Location"])  # werkzeug sends a backslash as %5C
    assert location.startswith("/")
    assert location[1] not in "/\\"


def test_cost_grid_uses_the_applied_traversability_rules(app_client_with_file):
    client, _, filename = app_client_with_file
    box = {
        "file": filename,
        "min_lat": 50.0,
        "min_lon": 14.0,
        "max_lat": 50.0005,
        "max_lon": 14.0005,
    }

    def alphas(**rules):
        data = client.get("/api/cost_grid", query_string={**box, **rules}).get_json()
        return set(np.unique(_decode_png_rgba(data["image"])[..., 3]).tolist())

    refuse_footways = "rules:\n  - match: {highway: footway}\n    traversable: false\n"
    assert 153 in alphas()  # the footway's path cells, under the rule file
    assert 153 not in alphas(traversability=refuse_footways)
    resp = client.get("/api/cost_grid", query_string={**box, "traversability": "rules: ["})
    assert resp.status_code == 400
