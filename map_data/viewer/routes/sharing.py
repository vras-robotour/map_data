"""Robot handoff routes: Robotour goal QR codes and magic-wormhole GPX transfers."""

import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from flask import (
    Response,
    abort,
    jsonify,
    request,
)
from flask.typing import ResponseReturnValue

from map_data.utils.qr import geo_uri, qr_png, qr_svg
from map_data.utils.serialization import atomic_write_text

from .common import (
    _json_object,
    bp,
)

logger = logging.getLogger(__name__)


def _qr_request() -> tuple[str, int, str | None]:
    """``(geo URI, scale, caption)`` from the query string; raises on bad input.

    ``caption`` is the text printed under the code - absent means the payload
    itself, an empty ``?caption=`` means none (the viewer draws its own, as
    real text rather than pixels).
    """
    lat, lon = float(request.args["lat"]), float(request.args["lon"])
    return geo_uri(lat, lon), int(request.args.get("scale", 12)), request.args.get("caption")


def _qr_response(body: bytes | str, mimetype: str, text: str, suffix: str) -> Response:
    """Wrap a rendered code, adding the download file name when asked for."""
    resp = Response(body, mimetype=mimetype)
    resp.headers["X-Geo-URI"] = text
    if request.args.get("download") == "1":
        name = text[4:].replace(",", "_") + suffix
        resp.headers["Content-Disposition"] = f'attachment; filename="qr_{name}"'
    return resp


@bp.route("/api/qr")
@bp.route("/api/qr.svg")
def get_qr() -> ResponseReturnValue:
    """
    QR code of a Robotour goal, as PNG or (``.svg``) vector art:
    ``/api/qr[.svg]?lat=50.11&lon=14.41[&scale=12][&download=1][&caption=]``.

    The payload is the geo URI the robot's ``qr_goal`` node parses
    (``geo:lat,lon``); ``scale`` is pixels per module (1-40); ``download=1``
    sets a file name so the browser saves it. 400 on bad coordinates. The
    PNG bakes the caption into the pixels; the SVG is sharp at any size and
    its caption is real text, so prefer ``/api/qr.svg`` for a screen or a
    printer (``scale`` then only sets the default pixel size).
    """
    try:
        text, scale, caption = _qr_request()
    except (KeyError, ValueError) as e:
        abort(400, f"lat/lon required: {e}")
    if request.path.endswith(".svg"):
        svg = qr_svg(text, scale=scale, caption=caption)
        return _qr_response(svg, "image/svg+xml", text, ".svg")
    return _qr_response(qr_png(text, scale=scale, caption=caption), "image/png", text, ".png")


#: Most ``wormhole send`` subprocesses alive at once; more answer 429.
MAX_ACTIVE_TRANSFERS = 4


class TooManyTransfers(RuntimeError):
    """Raised by :meth:`WormholeManager.create_transfer` when :data:`MAX_ACTIVE_TRANSFERS` run."""


class WormholeExited(RuntimeError):
    """Raised by :meth:`WormholeManager.get_transfer_code` when ``wormhole`` exits first."""


class WormholeManager:
    """
    Manage ``magic-wormhole`` subprocesses that send a GPX file to a companion app.

    Each transfer runs an actual ``wormhole send`` subprocess against a
    temp file; a background thread scrapes its output for the generated
    wormhole code, and cleans up the process and temp directory once the
    transfer finishes, fails, or is cancelled. State for all in-flight
    transfers lives in ``active_transfers``, keyed by a generated
    ``transfer_id``.
    """

    def __init__(self) -> None:
        """Initialize with no active transfers, warning once if the ``wormhole`` CLI is missing."""
        self.active_transfers: dict[str, dict[str, Any]] = {}
        self._create_lock = threading.Lock()
        if shutil.which("wormhole") is None:
            # Not fatal: only the sharing endpoints fail.
            logger.warning("'wormhole' command not found. magic-wormhole is required for sharing.")

    def create_transfer(self, gpx_data: str) -> str:
        """
        Start a ``wormhole send`` subprocess for *gpx_data* and return its transfer ID.

        *gpx_data* is written to a temp directory that lives until the
        process exits (:meth:`_capture_wormhole_code_thread`).

        Raises
        ------
        TooManyTransfers
            If :data:`MAX_ACTIVE_TRANSFERS` transfers are already running.
        RuntimeError
            If the ``wormhole`` subprocess fails to start.
        """
        with self._create_lock:
            if len(self.active_transfers) >= MAX_ACTIVE_TRANSFERS:
                raise TooManyTransfers("Too many wormhole transfers running, try again later")
            return self._start_transfer(gpx_data)

    def _start_transfer(self, gpx_data: str) -> str:
        """Spawn the subprocess and its capture thread; :meth:`create_transfer` holds the lock."""
        transfer_id = str(uuid.uuid4())
        temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        file_path = Path(temp_dir.name) / "path.gpx"
        atomic_write_text(file_path, gpx_data)

        cmd = ["wormhole", "send", str(file_path)]
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except Exception as e:
            temp_dir.cleanup()
            msg = f"Failed to start wormhole process: {e}"
            raise RuntimeError(msg) from e

        logger.info("Starting wormhole transfer %s (pid %s): %s", transfer_id, process.pid, cmd)
        self.active_transfers[transfer_id] = {
            "process": process,
            "temp_dir": temp_dir,
            "code": None,
            "code_ready": threading.Event(),
        }
        threading.Thread(
            target=self._capture_wormhole_code_thread,
            args=(transfer_id,),
            daemon=True,
        ).start()
        return transfer_id

    def _capture_wormhole_code_thread(self, transfer_id: str) -> None:
        """
        Background-thread target: scrape the wormhole code and await process exit.

        Reads the subprocess's output until the ``"Wormhole code is: ..."``
        line, records it on ``active_transfers[transfer_id]["code"]`` and
        sets its ``"code_ready"`` event (waking up :meth:`get_transfer_code`),
        then waits (up to 600 s, then kills it) for the process to exit.
        Always calls :meth:`_cleanup_transfer` on exit (success, failure, or
        exception), setting ``"code_ready"`` first so a waiter wakes up at once
        when the process exits without a code.
        """
        transfer_info = self.active_transfers.get(transfer_id)
        if not transfer_info:
            return
        process = transfer_info["process"]
        try:
            for line in process.stdout:
                match = re.search(r"Wormhole code is: (\S+-\S+-\S+)", line)
                if match:
                    transfer_info["code"] = match.group(1)
                    transfer_info["code_ready"].set()
                    logger.info("Wormhole code for transfer %s: %s", transfer_id, match.group(1))
                    break
                if line.strip():
                    transfer_info["last_line"] = line.strip()
                    logger.warning("Wormhole output (%s): %s", transfer_id, line.strip())
            process.wait(timeout=600)  # the receiver may take minutes to type the code
        except subprocess.TimeoutExpired:
            logger.info("Wormhole transfer %s not received in time, stopping it", transfer_id)
            process.kill()
        except Exception:
            logger.exception("Error in wormhole thread for %s", transfer_id)
            if process.poll() is None:
                process.kill()
        finally:
            transfer_info["code_ready"].set()
            self._cleanup_transfer(transfer_id)

    def get_transfer_code(self, transfer_id: str, timeout: float = 10) -> str | None:
        """
        Block until a transfer's wormhole code is available, or *timeout* elapses.

        Returns the code, or ``None`` if *transfer_id* is unknown or the code
        was not captured within *timeout*.

        Raises
        ------
        WormholeExited
            If the process exited without printing a code; the message is its
            last output line.
        """
        transfer_info = self.active_transfers.get(transfer_id)
        if transfer_info and transfer_info["code_ready"].wait(timeout):
            if transfer_info["code"] is None:
                raise WormholeExited(
                    transfer_info.get("last_line") or "wormhole exited without a code"
                )
            return str(transfer_info["code"])
        return None

    def cancel_transfer(self, transfer_id: str) -> tuple[bool, str]:
        """
        Kill an active transfer's ``wormhole`` subprocess.

        Bookkeeping and the temp directory are still cleaned up by
        :meth:`_capture_wormhole_code_thread` observing the process exit.

        Returns
        -------
        tuple of (bool, str)
            ``(True, "Transfer cancelled")`` on success, or ``(False,
            "Invalid or unknown transfer ID")`` if *transfer_id* isn't active.
        """
        # get, not a membership check: the capture thread may pop the entry meanwhile.
        transfer_info = self.active_transfers.get(transfer_id)
        if transfer_info is None:
            return False, "Invalid or unknown transfer ID"
        logger.info("Cancelling wormhole transfer %s", transfer_id)
        process = transfer_info["process"]
        if process.poll() is None:
            process.kill()
        return True, "Transfer cancelled"

    def _cleanup_transfer(self, transfer_id: str) -> None:
        """Remove a finished transfer's bookkeeping entry and delete its temp directory."""
        transfer = self.active_transfers.pop(transfer_id, None)
        if transfer:
            transfer["temp_dir"].cleanup()


wormhole_manager = WormholeManager()


@bp.route("/api/create_wormhole", methods=["POST"])
def create_wormhole() -> ResponseReturnValue:
    """
    Start sending the body's ``gpx`` text to a companion app via ``magic-wormhole``.

    Waits up to 15 s for the wormhole code, cancelling the transfer if it
    does not come. Returns ``{"success": true, "code": ..., "transfer_id": ...}``;
    400 if ``gpx`` is missing or not a string, 429 if :data:`MAX_ACTIVE_TRANSFERS`
    transfers run, 500 if no code came in time (or ``wormhole`` exited first, with its
    last output line) or on an error.
    """
    gpx_data = _json_object().get("gpx")
    if not gpx_data:
        abort(400, "No GPX data provided")
    if not isinstance(gpx_data, str):
        abort(400, "gpx must be a string")

    try:
        transfer_id = wormhole_manager.create_transfer(gpx_data)
        code = wormhole_manager.get_transfer_code(transfer_id, timeout=15)
    except TooManyTransfers as e:
        abort(429, str(e))
    except WormholeExited as e:
        abort(500, f"wormhole failed: {e}")
    except Exception:
        logger.exception("Error creating wormhole")
        abort(500, "Internal server error")
    if not code:
        wormhole_manager.cancel_transfer(transfer_id)
        abort(500, "Failed to capture wormhole code in time")
    return jsonify({"success": True, "code": code, "transfer_id": transfer_id})


@bp.route("/api/cancel_wormhole", methods=["POST"])
def cancel_wormhole() -> ResponseReturnValue:
    """
    Cancel the wormhole transfer with the body's ``transfer_id``.

    Returns ``{"success": true, "message": ...}``; 400 if the body is not
    JSON or ``transfer_id`` is missing or not a string, 404 if the transfer is unknown.
    """
    transfer_id = _json_object().get("transfer_id")
    if not transfer_id:
        abort(400, "No transfer_id provided")
    if not isinstance(transfer_id, str):
        abort(400, "transfer_id must be a string")
    success, message = wormhole_manager.cancel_transfer(transfer_id)
    if not success:
        abort(404, message)
    return jsonify({"success": True, "message": message})
