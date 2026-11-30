"""File routes: viewer page, file listing, mapdata GeoJSON, OSM fetch, uploads, export."""

import copy
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import utm
from flask import (
    Response,
    abort,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
)
from flask.typing import ResponseReturnValue
from gpxpy.gpx import GPXException
from werkzeug.exceptions import HTTPException

from map_data.annotations import apply_way_and_tag_edits
from map_data.edits import load_annotations
from map_data.map_data import MapData
from map_data.utils.serialization import map_data_to_dict
from map_data.utils.way import SPLIT_OF_TAG

from ..cache import load_mapdata_cached, mapdata_geojson_cached
from ..helpers import mapdata_to_geojson
from .common import (
    MAX_FETCH_AREA_KM2,
    _annotation_path,
    _bbox_area_km2,
    _get_data_dir,
    _json_object,
    _mapdata_path,
    _require_args,
    _validated_bbox,
    _validated_number,
    bp,
    get_merged_mapdata,
)

logger = logging.getLogger(__name__)


@bp.route("/")
def index() -> str:
    """Render the viewer's single-page HTML shell."""
    return render_template("index.html")


@bp.route("/api/files")
def list_files() -> Response:
    """
    List available data files in the data directory.

    Returns
    -------
    Response
        JSON ``{"mapdata": [name, ...], "gpx": [name, ...]}``, sorted by
        filename. Both lists are empty (not an error) if the data
        directory doesn't exist yet.

    """
    result: dict[str, list[str]] = {"mapdata": [], "gpx": []}
    try:
        for p in sorted(_get_data_dir().iterdir()):
            if p.suffix == ".mapdata":
                result["mapdata"].append(p.name)
            elif p.suffix == ".gpx":
                result["gpx"].append(p.name)
    except FileNotFoundError:
        pass
    return jsonify(result)


def _merged_mapdata_geojson(path: Path, store: dict[str, Any]) -> dict[str, Any]:
    """
    Build the ``/api/mapdata`` FeatureCollection for a mapdata *path* edited by *store*.

    Way edits and tag overrides only; freehand annotations are drawn by the
    client. A shallow copy of the cached map suffices: both passes rebind
    the map's attributes and never mutate a shared ``Way``.
    """
    map_data = copy.copy(load_mapdata_cached(str(path)))

    apply_way_and_tag_edits(map_data, store)
    return mapdata_to_geojson(map_data)


@bp.route("/api/mapdata")
def get_mapdata() -> ResponseReturnValue:
    """
    Return a mapdata file, with its way edits applied, as a GeoJSON FeatureCollection.

    Query: ``file``. The serialized document is cached by
    `mapdata_geojson_cached` under the map's
    signature and the store's digest, which is also the ``ETag``: a matching
    ``If-None-Match`` gets a 304. 400 if ``file`` is missing, 404 if the file
    doesn't exist.
    """
    filename = _require_args("file")
    path = _mapdata_path(filename)
    store = load_annotations(str(_annotation_path(filename)))
    body, etag = mapdata_geojson_cached(
        str(path),
        store,
        lambda: current_app.json.dumps(_merged_mapdata_geojson(path, store)),
    )
    resp = current_app.response_class(body, mimetype="application/json")
    resp.set_etag(etag)
    # An edit changes the body under the same URL, so the browser must ask
    # every time; the ETag is what keeps that ask cheap.
    resp.headers["Cache-Control"] = "no-cache"
    return resp.make_conditional(request)


# Paths picked by a running fetch or GPX upload that has not written its map yet.
_reserved_paths: set[Path] = set()
_reserved_paths_lock = threading.Lock()


def _free_mapdata_path(data_dir: Path, stem: str, *, reserve: bool = False) -> Path:
    """
    Return ``<stem>.mapdata`` in *data_dir*, or ``<stem>_1.mapdata``, ``_2``, ... if taken.

    A name is taken by an existing map, a leftover annotation store (which
    would otherwise be applied to the new map) or a path in
    `_reserved_paths`. With *reserve*, the returned path is added there;
    the caller must discard it once the map is written or abandoned.
    """
    dest, counter = data_dir / f"{stem}.mapdata", 1
    with _reserved_paths_lock:
        while (
            dest.exists()
            or (data_dir / f"{dest.stem}.annotations.json").exists()
            or dest in _reserved_paths
        ):
            dest = data_dir / f"{stem}_{counter}.mapdata"
            counter += 1
        if reserve:
            _reserved_paths.add(dest)
    return dest


def _release_mapdata_path(path: Path) -> None:
    """Drop *path* from `_reserved_paths` (no-op if absent)."""
    with _reserved_paths_lock:
        _reserved_paths.discard(path)


def _publish_mapdata(tmp: Path, dest: Path) -> Path:
    """
    Move the finished map *tmp* to *dest*, or to the next free name if *dest* exists by now.

    The reservation only covers this process; ``os.link`` fails instead of replacing a
    map another process (``create_mapdata``, a second viewer) wrote meanwhile. Returns
    the path the map was saved under; *tmp* is removed either way.
    """
    try:
        while True:
            try:
                os.link(tmp, dest)
                return dest
            except FileExistsError:
                dest = _free_mapdata_path(dest.parent, dest.stem)
            except OSError:
                # shortcut: no hard links here (FAT, some FUSE), so another process writing
                # the same name meanwhile is overwritten; fine for a single viewer
                os.replace(tmp, dest)
                return dest
    finally:
        tmp.unlink(missing_ok=True)


_fetch_tasks: dict[str, dict[str, Any]] = {}

# Overpass fetches (fetch_area threads and upload_gpx) running at once; more answer 429.
_overpass_slots = threading.BoundedSemaphore(2)

#: How long a terminal ("done"/"failed") fetch task is retained, in seconds,
#: before it is evicted -- either by a poll in `fetch_area_status` or by
#: the sweep in `fetch_area`.
FETCH_TASK_RETENTION_S = 60.0


def _stamp_or_evict_if_stale(task_id: str, task: dict[str, Any], now: float) -> None:
    """
    Stamp a terminal task's ``completed_at``, or evict it once it is older than the retention.

    Non-terminal tasks are left alone. Eviction only pops it from
    ``_fetch_tasks``, so a caller holding *task* can still return it once.
    """
    if task.get("status") not in ("done", "failed"):
        return
    completed_at = task.setdefault("completed_at", now)
    if now - completed_at > FETCH_TASK_RETENTION_S:
        _fetch_tasks.pop(task_id, None)


# Upper bounds for the MapData parse options; the fetch-area limit caps the margin anyway.
_MAX_GRID_MARGIN_M = 10_000.0
_MAX_BUFFER_M = 100.0
_BUFFER_KINDS = ("road", "footway", "barrier")


def _validated_size(value: Any, name: str) -> float | None:
    """Validate a buffer size in metres (``None``: the default); a 0 m buffer has no geometry."""
    if value is None:
        return None
    num = _validated_number(value, name, 0.0, _MAX_BUFFER_M)
    if num == 0:
        abort(400, f"{name} must be above 0")
    return num


def _validated_parse_options(opts: dict[str, Any]) -> dict[str, Any]:
    """
    Validate the optional ``grid_margin``, ``obstacle_radius`` and ``buffer_widths`` of *opts*.

    Each is a number in metres (``buffer_widths`` an object of them by
    ``road``/``footway``/``barrier``); a missing or ``null`` one means the default.
    ``grid_margin`` may be 0, the others not: a 0 m buffer leaves the way or
    obstacle without geometry.

    Returns
    -------
    dict
        The three as `MapData` keyword arguments.

    Raises
    ------
    werkzeug.exceptions.HTTPException
        400 if one is not a number in range or ``buffer_widths`` has another key.

    """
    margin = opts.get("grid_margin")
    out: dict[str, Any] = {
        "grid_margin": None
        if margin is None
        else _validated_number(margin, "grid_margin", 0.0, _MAX_GRID_MARGIN_M),
        "obstacle_radius": _validated_size(opts.get("obstacle_radius"), "obstacle_radius"),
    }
    widths = opts.get("buffer_widths")
    if widths is not None:
        if not isinstance(widths, dict) or not set(widths) <= set(_BUFFER_KINDS):
            abort(400, f"buffer_widths must be an object with {'/'.join(_BUFFER_KINDS)} widths")
        widths = {
            k: _validated_size(v, f"buffer_widths.{k}") for k, v in widths.items() if v is not None
        }
    out["buffer_widths"] = widths
    return out


class _FetchFailed(Exception):
    """Raised by `_query_parse_save` when the Overpass query or parse step fails."""

    def __init__(self, stage: str, error: str) -> None:
        """*stage* is ``"query"`` or ``"parse"``, letting callers pick an appropriate response."""
        super().__init__(error)
        self.stage = stage


def _query_parse_save(
    md: MapData,
    out_path: Path,
    progress_cb: Any = None,
    on_parse_start: Any = None,
) -> dict[str, Any]:
    """
    Query Overpass, parse the result into *md*, and save it to *out_path*.

    Saved to the next free name instead if *out_path* exists by then (`_publish_mapdata`).

    *progress_cb* goes to ``md.run_queries``; *on_parse_start* is called
    once querying succeeds.

    Returns
    -------
    dict
        ``{"filename", "roads", "footways", "barriers", "crossroads"}``.

    Raises
    ------
    _FetchFailed
        If the Overpass query comes back empty, or parsing fails.

    """
    md.run_queries(progress_cb=progress_cb)
    if md.osm_data is None:
        raise _FetchFailed("query", "Overpass API unavailable — try again later")
    if on_parse_start:
        on_parse_start()
    if md.run_parse() != 0:
        raise _FetchFailed("parse", "Parsing failed")
    tmp = out_path.with_name(f"{out_path.name}.{uuid.uuid4().hex}.tmp")
    md.save(str(tmp))
    out_path = _publish_mapdata(tmp, out_path)
    return {
        "filename": out_path.name,
        "roads": len(md.roads_list),
        "footways": len(md.footways_list),
        "barriers": len(md.barriers_list),
        "crossroads": len(md.crossroads_list),
    }


def _run_fetch_task(task_id: str, md: MapData, out_path: Path) -> None:
    """
    Fetch, parse, and save OSM data for a bounding box; the target of `fetch_area`'s thread.

    *md* is the unqueried map of the box. Progress goes to
    ``_fetch_tasks[task_id]``: ``"querying"`` (with a ``"detail"``),
    ``"parsing"``, then ``"done"`` (with ``"result"``) or ``"failed"`` (with
    ``"error"``). Exceptions are recorded as failures, never raised: there is
    no request to report them to.
    """
    try:

        def _report(detail: str) -> None:
            _fetch_tasks[task_id] = {"status": "querying", "detail": detail}

        def _parsing_started() -> None:
            _fetch_tasks[task_id] = {"status": "parsing", "detail": "Parsing OSM data…"}

        _report("Querying Overpass…")
        result = _query_parse_save(
            md, out_path, progress_cb=_report, on_parse_start=_parsing_started
        )
        _fetch_tasks[task_id] = {"status": "done", "result": result}
    except _FetchFailed as e:
        logger.warning("fetch task %s failed at %s: %s", task_id, e.stage, e)
        _fetch_tasks[task_id] = {"status": "failed", "error": str(e)}
    except Exception:
        logger.exception("fetch task %s failed", task_id)
        _fetch_tasks[task_id] = {"status": "failed", "error": "Internal server error"}
    finally:
        _release_mapdata_path(out_path)
        _overpass_slots.release()


@bp.route("/api/fetch_area", methods=["POST"])
def fetch_area() -> Response:
    """
    Start a background OSM fetch for a lat/lon bounding box; poll `fetch_area_status`.

    Parameters (JSON body)
    -----------------------
    min_lat, min_lon, max_lat, max_lon : float
        WGS84 box, min < max on each axis, at most
        `MAX_FETCH_AREA_KM2`.
    name : str
        Output stem, sanitized to ``[A-Za-z0-9_-]``; saved as
        ``<name>.mapdata`` or the next free name (`_free_mapdata_path`).
    grid_margin, obstacle_radius, buffer_widths : optional
        Passed to `MapData`, see `_validated_parse_options`.

    Returns
    -------
    Response
        JSON ``{"task_id": ...}``.

    Raises
    ------
    werkzeug.exceptions.HTTPException
        400 if a field is missing or invalid, the box is too large, or
        ``name`` sanitizes to empty. 429 if two Overpass fetches already run.

    """
    body = _json_object()
    for field in ("min_lat", "min_lon", "max_lat", "max_lon", "name"):
        if field not in body:
            abort(400, f"Missing field: {field}")

    min_lat, min_lon, max_lat, max_lon = _validated_bbox(
        body["min_lat"], body["min_lon"], body["max_lat"], body["max_lon"]
    )

    name = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(body["name"]).strip())
    if not name:
        abort(400, "name is empty after sanitizing")

    parse_opts = _validated_parse_options(body)

    data_dir = _get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    corners = np.array(
        [
            [min_lat, min_lon],
            [min_lat, max_lon],
            [max_lat, min_lon],
            [max_lat, max_lon],
        ],
    )
    easting, northing, zone_number, zone_letter = utm.from_latlon(corners[:, 0], corners[:, 1])
    try:
        md = MapData(
            (np.column_stack([easting, northing]), zone_number, zone_letter),
            coords_type="array",
            **parse_opts,
        )
    except (TypeError, ValueError) as e:
        abort(400, f"Invalid parse options: {e}")
    # The download is the box plus grid_margin, so the limit applies to that.
    area_km2 = _bbox_area_km2(md.min_lat, md.min_long, md.max_lat, md.max_long)
    if area_km2 > MAX_FETCH_AREA_KM2:
        abort(
            400,
            f"Requested area with its margin is {area_km2:.1f} km², which exceeds the "
            f"{MAX_FETCH_AREA_KM2:.0f} km² limit for a single fetch. Draw a smaller area.",
        )

    if not _overpass_slots.acquire(blocking=False):
        abort(429, "Too many OSM fetches running, try again later")
    # Also evict here, or tasks whose client stopped polling would pile up.
    now = time.time()
    for stale_id, task in list(_fetch_tasks.items()):
        _stamp_or_evict_if_stale(stale_id, task, now)
    task_id = str(uuid.uuid4())
    _fetch_tasks[task_id] = {"status": "pending"}
    # Reserved, as the map is only written when the background task finishes.
    out_path = _free_mapdata_path(data_dir, name, reserve=True)
    try:
        threading.Thread(
            target=_run_fetch_task,
            args=(task_id, md, out_path),
            daemon=True,
        ).start()
    except BaseException:
        _release_mapdata_path(out_path)
        _overpass_slots.release()
        raise
    return jsonify({"task_id": task_id})


@bp.route("/api/fetch_area/<task_id>", methods=["GET"])
def fetch_area_status(task_id: str) -> Response:
    """
    Return the task record of a `fetch_area` job (see `_run_fetch_task`).

    A finished task is kept for `FETCH_TASK_RETENTION_S` after it is
    first seen finished; 404 for an unknown or evicted *task_id*.
    """
    task = _fetch_tasks.get(task_id)
    if task is None:
        abort(404, "Unknown task ID")
    _stamp_or_evict_if_stale(task_id, task, time.time())
    return jsonify(task)


@bp.route("/api/upload_gpx", methods=["POST"])
def upload_gpx() -> Response:
    """
    Build and save a map around an uploaded GPX track, synchronously.

    The GPX itself is only kept in a temp directory. The map is saved as
    ``<name>.mapdata`` or the next free name (`_free_mapdata_path`).

    Parameters (multipart form)
    -----------------------------
    file : file
        The GPX track.
    name : str, optional
        Output stem, sanitized to ``[A-Za-z0-9_-]``; default the upload's stem.
    options : str, optional
        JSON object with optional ``grid_margin``, ``obstacle_radius`` and
        ``buffer_widths``, as for `fetch_area`.

    Returns
    -------
    Response
        JSON ``{"filename", "roads", "footways", "barriers", "crossroads"}``.

    Raises
    ------
    werkzeug.exceptions.HTTPException
        400 if the file (not a GPX, or no points), ``name`` or ``options`` is
        invalid or the area is too large. 429 if two Overpass fetches already
        run. 503 if Overpass is unreachable. 500 if parsing fails or on an
        unexpected error.

    """
    if "file" not in request.files:
        abort(400, "No file part")
    file = request.files["file"]
    if not file.filename:
        abort(400, "No selected file")

    name = request.form.get("name")
    if not name:
        name = Path(file.filename).stem

    name = re.sub(r"[^a-zA-Z0-9_\-]", "_", name.strip())
    if not name:
        abort(400, "name is empty after sanitizing")

    try:
        parse_opts = json.loads(request.form.get("options", "{}"))
    except ValueError:
        abort(400, "options must be JSON")
    if not isinstance(parse_opts, dict):
        abort(400, "options must be a JSON object")
    parse_opts = _validated_parse_options(parse_opts)

    data_dir = _get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        gpx_tmp_path = Path(tmp_dir) / "upload.gpx"
        file.save(gpx_tmp_path)

        try:
            try:
                md = MapData(
                    str(gpx_tmp_path),
                    coords_type="file",
                    **parse_opts,
                )
            except (TypeError, ValueError, GPXException) as e:
                abort(400, f"Invalid GPX or options: {e}")
            area_km2 = _bbox_area_km2(md.min_lat, md.min_long, md.max_lat, md.max_long)
            if area_km2 > MAX_FETCH_AREA_KM2:
                abort(
                    400,
                    f"Track's surrounding area is {area_km2:.1f} km², which exceeds the "
                    f"{MAX_FETCH_AREA_KM2:.0f} km² limit for a single fetch.",
                )

            if not _overpass_slots.acquire(blocking=False):
                abort(429, "Too many OSM fetches running, try again later")
            out_path = _free_mapdata_path(data_dir, name, reserve=True)
            # MapData caches the OSM response next to coords_file: keep it beside the map
            md.coords_file = str(out_path.with_suffix(".gpx"))
            try:
                result = _query_parse_save(md, out_path)
            except _FetchFailed as e:
                logger.warning("GPX upload fetch failed at %s: %s", e.stage, e)
                abort(503 if e.stage == "query" else 500, str(e))
            finally:
                _release_mapdata_path(out_path)
                _overpass_slots.release()

            return jsonify(result)
        except Exception as e:
            if isinstance(e, HTTPException):
                raise
            logger.exception("Error processing GPX upload")
            abort(500, "Internal server error")


@bp.route("/api/upload_mapdata", methods=["POST"])
def upload_mapdata() -> Response:
    """
    Save an uploaded ``.mapdata`` file to the data directory.

    Saved as ``<stem>.mapdata`` (lower-case extension, as the file list matches it
    case-sensitively) or the next free name (`_free_mapdata_path`);
    it is validated under a temp name, so an unloadable file never appears in the
    list. Returns ``{"filename": ...}``, the name saved under; 400 for a missing,
    misnamed or unloadable file.
    """
    if "file" not in request.files:
        abort(400, "No file part")
    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".mapdata"):
        abort(400, "File must have a .mapdata extension")

    data_dir = _get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    dest = _free_mapdata_path(data_dir, Path(file.filename).stem, reserve=True)
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        file.save(tmp)
        try:
            MapData.load(str(tmp))
        except Exception as e:
            logger.warning("Rejected uploaded .mapdata %s: %r", dest.name, e)
            abort(400, "Invalid .mapdata file")
        saved = _publish_mapdata(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
        _release_mapdata_path(dest)

    return jsonify({"filename": saved.name})


def _download(
    payload: dict[str, Any],
    download_name: str,
    mimetype: str,
    indent: int | None = None,
) -> Response:
    """JSON-serialize *payload* and send it as a downloadable attachment."""
    buf = io.BytesIO(json.dumps(payload, indent=indent).encode("utf-8"))
    return send_file(buf, as_attachment=True, download_name=download_name, mimetype=mimetype)


@bp.route("/api/export")
def export_mapdata() -> Response:
    """
    Download a mapdata file with all its edits applied as ``<stem>.exported.mapdata``.

    Query: ``file``. A split segment (``"<id>:<index>"``) is a way of its own
    there, with the next free negative ID and a ``split_of`` tag
    holding the original way ID, so the viewer can edit it once the export is
    uploaded. Nothing is written to the data directory. 400 if
    ``file`` is missing, 404 if the file doesn't exist.
    """
    filename = _require_args("file")

    md, _ = get_merged_mapdata(filename)
    if md is None:
        abort(404, f"File not found: {filename}")

    data = map_data_to_dict(md)
    ways = [w for key in ("roads", "footways", "barriers") for w in data[key]]
    # Only split segments get new IDs. Older maps' string IDs such as "-1" (merged
    # relation chains) stay, and the store reads them as numbers, so go below them too.
    next_id = min([0, *(int(str(w["id"]).split(":")[0]) for w in ways)]) - 1
    for w in ways:
        if ":" in str(w["id"]):
            # A re-split segment keeps the tag of the export it came from.
            w["tags"] = {SPLIT_OF_TAG: str(w["id"]).split(":")[0], **w["tags"]}
            w["id"], next_id = next_id, next_id - 1

    base = Path(filename).stem
    return _download(data, f"{base}.exported.mapdata", "application/json", indent=2)


@bp.route("/api/export/geojson")
def export_geojson() -> Response:
    """
    Download a mapdata file with all its edits applied as ``<stem>.geojson``, for GIS tools.

    Query: ``file``. 400 if ``file`` is missing, 404 if the file doesn't exist.
    """
    filename = _require_args("file")

    md, _ = get_merged_mapdata(filename)
    if md is None:
        abort(404, f"File not found: {filename}")

    base = Path(filename).stem
    return _download(mapdata_to_geojson(md), f"{base}.geojson", "application/geo+json")
