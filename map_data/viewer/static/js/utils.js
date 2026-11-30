// ── Geometry helpers ──────────────────────────────────────────────────────────
function circleToPolygon(center, radiusM, numPts) {
    const R = 6371000;
    const dLat = (radiusM / R) * (180 / Math.PI);
    const dLon = dLat / Math.cos(center.lat * Math.PI / 180);
    const coords = [];
    for (let i = 0; i <= numPts; i++) {
        const a = (i * 2 * Math.PI) / numPts;
        coords.push([center.lng + dLon * Math.cos(a), center.lat + dLat * Math.sin(a)]);
    }
    return { type: 'Polygon', coordinates: [coords] };
}

function _cloneLatLngs(lls) {
    if (!lls || !lls.length) return lls;
    if (Array.isArray(lls[0])) return lls.map(_cloneLatLngs);
    return lls.map(ll => ({ lat: ll.lat, lng: ll.lng }));
}

function _applyDeltaInPlace(lls, orig, dlat, dlng) {
    for (let i = 0; i < lls.length; i++) {
        if (Array.isArray(lls[i])) {
            _applyDeltaInPlace(lls[i], orig[i], dlat, dlng);
        } else {
            lls[i].lat = orig[i].lat + dlat;
            lls[i].lng = orig[i].lng + dlng;
        }
    }
}

function escHtml(s) {
    // textContent -> innerHTML escapes &, <, > but not quotes; the quote
    // replacements make the result safe inside attribute values too.
    if (s === null || s === undefined) return '';
    return Object.assign(document.createElement('span'), { textContent: String(s) }).innerHTML
        .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

// Builds one "key / value / delete" row for the way-edit and annotation
// extra-properties forms. `cls` is the input class prefix ('we' or 'ep') the
// save handler later queries by (e.g. '.we-key').
function kvRow(cls, k = '', v = '') {
    return `<div class="d-flex gap-1 mb-1">
      <input class="form-control form-control-sm bg-dark text-light border-secondary ${cls}-key"
             placeholder="key" value="${escHtml(k)}" style="flex:1;font-size:0.75rem;">
      <input class="form-control form-control-sm bg-dark text-light border-secondary ${cls}-val"
             placeholder="value" value="${escHtml(v)}" style="flex:1;font-size:0.75rem;">
      <button type="button" class="btn btn-sm btn-outline-danger px-1"
              aria-label="Remove property"
              onclick="this.closest('.d-flex').remove()">×</button>
    </div>`;
}

// ── CSRF header on same-origin API calls ─────────────────────────────────────
// With MAP_DATA_ACCESS_TOKEN set, the server requires a custom header on
// cookie-authenticated state-changing requests as CSRF proof (cross-site pages
// can't set one without a CORS preflight, which the server never grants).
// Cross-origin URLs (tile/CDN hosts) are left alone so they need no preflight.
const _rawFetch = window.fetch.bind(window);
window.fetch = function (input, init) {
    if (typeof input === 'string' || input instanceof URL) {
        const url = String(input);
        const isAbsolute = /^[a-z][a-z0-9+.-]*:\/\//i.test(url) || url.startsWith('//');
        if (!isAbsolute || url.startsWith(window.location.origin + '/')) {
            init = Object.assign({}, init);
            const headers = new Headers(init.headers || {});
            if (!headers.has('X-Requested-With')) headers.set('X-Requested-With', 'XMLHttpRequest');
            init.headers = headers;
        }
    }
    return _rawFetch(input, init);
};

// Flask's abort() answers with an HTML page; JSON error handlers return {"error": "..."}.
async function errorText(res) {
    const raw = await res.text();
    try {
        const data = JSON.parse(raw);
        if (data && typeof data === 'object' && data.error) {
            return String(data.error).trim();
        }
    } catch (_) {}
    const doc = new DOMParser().parseFromString(raw, 'text/html');
    const msg = (doc.querySelector('p') || doc.body)?.textContent?.trim();
    return msg || raw.trim();
}

// Shows `msg` in the error element `id`, or hides it when `msg` is empty.
function showError(id, msg) {
    const el = document.getElementById(id);
    el.textContent = msg || '';
    el.hidden = !msg;
}

async function copyToClipboard(text) {
    try {
        await navigator.clipboard.writeText(String(text));
        setStatus(`Copied ${text}`, 'text-success');
    } catch (_) {
        setStatus('Clipboard unavailable', 'text-warning');
    }
}

function snapshotAnnBaselines() {
    annBaselineGeoms = {};
    annotations.forEach(a => {
        annBaselineGeoms[a.id] = structuredClone(a.geometry);
    });
}

function _annStyle(ann) {
    if (!ann) return STYLES.annotation;
    return ann.type === 'path' ? STYLES.path : STYLES.annotation;
}

function _layerBaseStyle(layer) {
    const ann = annotations.find(a => a.id === layer.options._ann_id);
    return _annStyle(ann || {});
}

// One SVG renderer shared by every handle and the way-drag ghost: a renderer per marker meant two
// extra <svg> elements per node. Layers keep their add order inside it, so the ghost (added first)
// stays under the node handles.
let _handleRenderer = null;
function handleRenderer() { return _handleRenderer ??= L.svg(); }

// Visible circle-marker handle plus a larger transparent hit target at the same
// point, sharing the mousedown handler and cursor. Returns [visible, hit]; the
// caller adds both to its layer group.
function makeHandle(latlng, style, hitRadius, cursor, onDown) {
    const visible = L.circleMarker(latlng, { bubblingMouseEvents: false, renderer: handleRenderer(), ...style });
    visible.on('mousedown', onDown);
    visible.on('add', () => { const el = visible.getElement(); if (el) el.style.cursor = cursor; });

    const hit = L.circleMarker(latlng, {
        radius: hitRadius, fillOpacity: 0, opacity: 0,
        bubblingMouseEvents: false, renderer: handleRenderer(), interactive: true,
    });
    hit.on('mousedown', onDown);
    hit.on('add', () => { const el = hit.getElement(); if (el) el.style.cursor = cursor; });

    return [visible, hit];
}

// Context-menu popup at `latlng` with one button per [label, onClick] entry;
// the popup is closed before the handler runs.
function showMenu(latlng, entries, { minWidth = 150 } = {}) {
    const container = document.createElement('div');
    container.className = 'context-menu';
    entries.forEach(([label, onClick]) => {
        const btn = document.createElement('button');
        btn.innerHTML = label;
        btn.onclick = () => { map.closePopup(); onClick(); };
        container.appendChild(btn);
    });
    L.popup({ minWidth, className: 'planner-popup', offset: [0, -5], closeButton: false })
        .setLatLng(latlng)
        .setContent(container)
        .openOn(map);
}

// The number in input `id`, or undefined for an empty or invalid field: JSON.stringify
// then leaves the key out and the server uses its default.
function readNumber(id) {
    const v = parseFloat(document.getElementById(id)?.value);
    return Number.isFinite(v) ? v : undefined;
}

// Reads the grid_margin/obstacle_radius/buffer_widths fields shared by the
// fetch-area, GPX-upload advanced options (see the `advanced` Jinja macro).
function readFetchOptions(prefix) {
    return {
        grid_margin: readNumber(`${prefix}-grid-margin`),
        obstacle_radius: readNumber(`${prefix}-obstacle-radius`),
        buffer_widths: {
            road: readNumber(`${prefix}-buf-road`),
            footway: readNumber(`${prefix}-buf-footway`),
            barrier: readNumber(`${prefix}-buf-barrier`),
        },
    };
}

function getSubtype(feature, cat) {
    const tags = feature.properties.tags || {};
    if (cat === 'road' || cat === 'footway') return tags.highway || 'other';
    if (cat === 'barrier') return tags.barrier || 'other';
    return 'other';
}
