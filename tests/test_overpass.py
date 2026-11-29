import http.client
import json
from unittest.mock import patch

import overpy
import pytest

from map_data.utils.overpass import OverpassClient

MINIMAL_OVERPASS_JSON = json.dumps({"version": 0.6, "elements": []})

# Overpass reports query timeouts/memory exhaustion as HTTP 200 with a
# JSON body carrying a "remark" instead of a proper error status.
REMARK_ERROR_JSON = json.dumps(
    {
        "version": 0.6,
        "elements": [],
        "remark": 'runtime error: Query timed out in "query" at line 1.',
    },
)

HTML_ERROR_BODY = "<html><body>Overpass is too busy</body></html>"


def _resp(status_code, text=""):
    return (status_code, text)


def test_query_raw_success():
    client = OverpassClient()
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", return_value=_resp(200, MINIMAL_OVERPASS_JSON)),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query")
    assert result == MINIMAL_OVERPASS_JSON


def test_query_raw_result_parses_to_overpy_result():
    client = OverpassClient()
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", return_value=_resp(200, MINIMAL_OVERPASS_JSON)),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        raw = client.query_raw("test query")
    assert isinstance(client.api.parse_json(raw), overpy.Result)


def test_query_raw_rate_limited_rotates_endpoint():
    client = OverpassClient()
    side_effects = [_resp(429), _resp(200, MINIMAL_OVERPASS_JSON)]
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", side_effect=side_effects),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query", retries=2)
    assert result == MINIMAL_OVERPASS_JSON
    assert client._endpoint_index > 0


def test_query_raw_server_error_retries():
    client = OverpassClient()
    side_effects = [_resp(500, "error"), _resp(200, MINIMAL_OVERPASS_JSON)]
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", side_effect=side_effects),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query", retries=2)
    assert result == MINIMAL_OVERPASS_JSON


def test_query_raw_remark_error_body_retries():
    client = OverpassClient()
    side_effects = [_resp(200, REMARK_ERROR_JSON), _resp(200, MINIMAL_OVERPASS_JSON)]
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", side_effect=side_effects),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query", retries=2)
    assert result == MINIMAL_OVERPASS_JSON
    assert client._endpoint_index > 0


def test_query_raw_html_body_retries():
    client = OverpassClient()
    side_effects = [_resp(200, HTML_ERROR_BODY), _resp(200, MINIMAL_OVERPASS_JSON)]
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", side_effect=side_effects),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query", retries=2)
    assert result == MINIMAL_OVERPASS_JSON
    assert client._endpoint_index > 0


def test_query_raw_persistent_remark_errors_return_none():
    client = OverpassClient()
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", return_value=_resp(200, REMARK_ERROR_JSON)),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query")
    assert result is None


def test_query_raw_exhausts_retries():
    client = OverpassClient()
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", return_value=_resp(500, "error")),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query", retries=3)
    assert result is None


def test_query_raw_request_exception():
    client = OverpassClient()
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", side_effect=TimeoutError("timeout")),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query", retries=3)
    assert result is None


def test_query_raw_http_exception_retries():
    client = OverpassClient()
    side_effects = [
        http.client.IncompleteRead(b"partial"),
        _resp(200, MINIMAL_OVERPASS_JSON),
    ]
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", side_effect=side_effects),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query", retries=2)
    assert result == MINIMAL_OVERPASS_JSON


def test_query_raw_default_retries_covers_every_endpoint_twice():
    client = OverpassClient()
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", return_value=_resp(500, "error")) as mock_post,
        patch("map_data.utils.overpass.time.sleep"),
    ):
        result = client.query_raw("test query")
    assert result is None
    assert mock_post.call_count == 2 * len(client.endpoints)


def test_query_raw_calls_on_attempt_with_endpoint_and_counts():
    client = OverpassClient()
    calls = []
    with (
        patch.object(client, "_wait_for_slot"),
        patch.object(client, "_http", return_value=_resp(200, MINIMAL_OVERPASS_JSON)),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        client.query_raw("test query", retries=2, on_attempt=lambda *args: calls.append(args))
    assert calls == [(client.endpoints[0], 1, 2)]


def test_wait_for_slot_skips_non_overpass_endpoint():
    client = OverpassClient()
    with (
        patch.object(client, "_http") as mock_get,
        patch("map_data.utils.overpass.time.sleep") as mock_sleep,
    ):
        client._wait_for_slot("https://overpass.private.coffee/api/interpreter")
    mock_get.assert_not_called()
    mock_sleep.assert_not_called()


def test_wait_for_slot_treats_no_slots_as_busy():
    client = OverpassClient()
    with (
        patch.object(
            client, "_http", return_value=_resp(200, "Rate limit: 2\nno slots available now")
        ),
        patch("map_data.utils.overpass.time.sleep") as mock_sleep,
    ):
        client._wait_for_slot("https://overpass-api.de/api/interpreter")
    mock_sleep.assert_called_once_with(60)


@pytest.mark.parametrize(
    "status_text",
    [
        "Connected as: 1234567890\nRate limit: 0\nCurrently running queries:\n",
        "<html><body>Maintenance</body></html>",
    ],
    ids=["no-rate-limit", "not-a-status-page"],
)
def test_wait_for_slot_does_not_wait_without_slot_accounting(status_text):
    client = OverpassClient()
    with (
        patch.object(client, "_http", return_value=_resp(200, status_text)),
        patch("map_data.utils.overpass.time.sleep") as mock_sleep,
    ):
        client._wait_for_slot("https://overpass-api.de/api/interpreter")
    mock_sleep.assert_not_called()


def test_wait_for_slot_returns_immediately_if_slots_available():
    client = OverpassClient()
    status_text = "2 slots available now\n"
    with (
        patch.object(client, "_http", return_value=_resp(200, status_text)),
        patch("map_data.utils.overpass.time.sleep") as mock_sleep,
    ):
        client._wait_for_slot("https://overpass-api.de/api/interpreter")
    mock_sleep.assert_not_called()


# /api/status bodies in the format overpass-api.de serves: with no free slot
# there is no "N slots available now" line, only "Slot available after" ones.
STATUS_BUSY = (
    "Connected as: 1234567890\n"
    "Current time: 2024-05-01T10:00:00Z\n"
    "Announced endpoint: z.overpass-api.de/api/\n"
    "Rate limit: 2\n"
    "Slot available after: 2024-05-01T10:01:10Z, in 70 seconds.\n"
    "Slot available after: 2024-05-01T10:00:40Z, in 40 seconds.\n"
    "Currently running queries (pid, space limit, time limit, start time):\n"
)
STATUS_ONE_FREE = (
    "Connected as: 1234567890\n"
    "Rate limit: 2\n"
    "1 slots available now.\n"
    "Slot available after: 2024-05-01T10:00:40Z, in 40 seconds.\n"
    "Currently running queries (pid, space limit, time limit, start time):\n"
)


def test_wait_for_slot_sleeps_until_first_slot_frees():
    client = OverpassClient()
    with (
        patch.object(client, "_http", return_value=_resp(200, STATUS_BUSY)),
        patch("map_data.utils.overpass.time.sleep") as mock_sleep,
    ):
        client._wait_for_slot("https://overpass-api.de/api/interpreter")
    mock_sleep.assert_called_once_with(42)


def test_wait_for_slot_caps_wait_at_max_wait():
    client = OverpassClient()
    with (
        patch.object(client, "_http", return_value=_resp(200, STATUS_BUSY)),
        patch("map_data.utils.overpass.time.sleep") as mock_sleep,
    ):
        client._wait_for_slot("https://overpass-api.de/api/interpreter", max_wait=10)
    mock_sleep.assert_called_once_with(10)


def test_wait_for_slot_returns_if_one_slot_free():
    client = OverpassClient()
    with (
        patch.object(client, "_http", return_value=_resp(200, STATUS_ONE_FREE)),
        patch("map_data.utils.overpass.time.sleep") as mock_sleep,
    ):
        client._wait_for_slot("https://overpass-api.de/api/interpreter")
    mock_sleep.assert_not_called()


def test_query_raw_status_probe_http_exception_still_queries():
    """A truncated /api/status response is not fatal: the query is still sent."""
    client = OverpassClient(endpoints=["https://overpass-api.de/api/interpreter"])

    def fake_http(url, data=None, timeout=None):
        if url.endswith("/api/status"):
            raise http.client.IncompleteRead(b"partial")
        return _resp(200, MINIMAL_OVERPASS_JSON)

    with (
        patch.object(client, "_http", side_effect=fake_http),
        patch("map_data.utils.overpass.time.sleep"),
    ):
        assert client.query_raw("test query") == MINIMAL_OVERPASS_JSON
