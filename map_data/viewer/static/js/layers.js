// ── Layers Management ───────────────────────────────────────────────────────

function _wayHidden(id) {
    const origId = String(id).split(':')[0];
    return hiddenWayIds.has(id) || hiddenWayIds.has(origId) || hiddenWayIds.has(Number(origId))
        || (currentAppMode === 'planner' && (plannerBlockedIds.has(id) || plannerBlockedIds.has(origId) || plannerBlockedIds.has(Number(origId))));
}

function setSubtypeVisible(cat, subtype, visible) {
    subtypeFilters[cat][subtype] = visible;
    const catLayer = geoLayers[cat];
    if (!catLayer) return;
    (subtypeLayers[cat][subtype] || []).forEach(layer => {
        if (visible) {
            if (!catLayer.hasLayer(layer) && !_wayHidden(layer._featureId))
                catLayer.addLayer(layer);
        } else {
            catLayer.removeLayer(layer);
        }
    });
}

function addAnnotationToLayer(ann) {
    L.geoJSON(ann.geometry, { style: _annStyle(ann) }).eachLayer(layer => {
        layer.options._ann_id = ann.id;
        ann._layer = layer;
        const cat = ann.type === 'path' ? 'path' : 'annotation';

        layer.on('click', e => {
            if (currentAppMode !== 'viewer') return;
            L.DomEvent.stopPropagation(e);
            if (currentMode === 'view') {
                selectAnnotation(ann, layer);
            }
        });

        layer.on('contextmenu', e => {
            if (currentAppMode !== 'viewer') return;
            L.DomEvent.stopPropagation(e);
            L.DomEvent.preventDefault(e);
            if (currentMode === 'view') {
                showAnnotationContextMenu(ann, layer, e.latlng);
            }
        });

        drawnItems.addLayer(layer);
    });
}

function renderAnnotationLayer() {
    if (currentMode === 'edit') disableAnnotationEditMode(); // unbind handles from the layers being dropped
    drawnItems.clearLayers();
    annotations.forEach(addAnnotationToLayer);
    const cb = document.querySelector(`[data-layer="annotation"]`);
    if (cb) {
        if (!cb.checked) map.removeLayer(drawnItems);
        else if (!map.hasLayer(drawnItems)) drawnItems.addTo(map);
    }
    if (typeof currentMode !== 'undefined' && currentMode === 'edit' && typeof enableAnnotationEditMode === 'function') {
        enableAnnotationEditMode();
    }
}

function filterLayers(query) {
    const q = query.toLowerCase().trim();

    // OSM categories: iterate subtypeLayers (persistent) so removed layers can be restored
    ['road', 'footway', 'barrier'].forEach(cat => {
        Object.values(subtypeLayers[cat] || {}).forEach(layers => {
            layers.forEach(l => {
                let visible = true;
                if (q) {
                    const id = String(l._featureId || '').toLowerCase();
                    const tags = l._featureRef?.properties?.tags || {};
                    const tagText = Object.values(tags).join(' ').toLowerCase();
                    visible = id.includes(q) || tagText.includes(q);
                }
                if (visible) {
                    const st = getSubtype(l._featureRef, cat);
                    if (subtypeFilters[cat][st] !== false && !_wayHidden(l._featureId)) {
                        if (!geoLayers[cat].hasLayer(l)) geoLayers[cat].addLayer(l);
                    } else {
                        geoLayers[cat].removeLayer(l);
                    }
                } else {
                    geoLayers[cat].removeLayer(l);
                }
            });
        });
    });

    // Annotations: iterate annotations array (persistent) using stored _layer reference
    annotations.forEach(ann => {
        const l = ann._layer;
        if (!l) return;
        let visible = true;
        if (q) {
            const id = String(ann.id || '').toLowerCase();
            const props = ann.properties || {};
            const annText = [ann.type || '', ...Object.keys(props), ...Object.values(props)]
                .join(' ').toLowerCase();
            visible = id.includes(q) || annText.includes(q);
        }
        if (visible) {
            if (!drawnItems.hasLayer(l)) drawnItems.addLayer(l);
        } else {
            drawnItems.removeLayer(l);
        }
    });
}

function toggleMapInteractivity(interactive) {
    ['road', 'footway', 'barrier', 'crossroad', 'waypoint'].forEach(cat => {
        const layer = geoLayers[cat];
        if (layer) {
            layer.eachLayer(l => {
                if (l.getElement()) {
                    l.getElement().style.pointerEvents = interactive ? 'auto' : 'none';
                }
            });
        }
    });

    drawnItems.eachLayer(l => {
        if (l.getElement()) {
            l.getElement().style.pointerEvents = interactive ? 'auto' : 'none';
        }
    });
}

function setupWayLayer(feature, layer, cat) {
    const st = getSubtype(feature, cat);
    if (!subtypeLayers[cat][st]) { subtypeLayers[cat][st] = []; subtypeFilters[cat][st] = true; }
    subtypeLayers[cat][st].push(layer);
    layer._featureId = feature.properties.id;
    layer._featureRef = feature;

    layer.on('click', e => {
        if (currentAppMode !== 'viewer') return;
        L.DomEvent.stopPropagation(e);
        if (currentMode === 'view') {
            selectWay(feature, layer, cat);
        } else if (currentMode === 'edit' && cat !== 'crossroad') {
            _highlight(layer, cat, feature);
            loadNodesForEditing(feature, layer);
        } else if (currentMode === 'delete' && cat !== 'crossroad') {
            layer._osmCat = cat;
            currentClickedLayer = layer;
            currentClickedFeature = feature;
            deleteCurrentWay();
        }
    });

    layer.on('contextmenu', e => {
        if (currentAppMode !== 'viewer') return;
        L.DomEvent.stopPropagation(e);
        L.DomEvent.preventDefault(e);
        if (currentMode === 'view' && cat !== 'crossroad') {
            showWayContextMenu(feature, layer, e.latlng, cat);
        }
    });
}

// Drop a way layer for good: off the map *and* out of subtypeLayers, otherwise
// filterLayers (search box, planner refilter) puts it back on the map.
function removeWayLayer(cat, layer) {
    geoLayers[cat]?.removeLayer(layer);
    const st = layer._featureRef ? getSubtype(layer._featureRef, cat) : null;
    if (subtypeLayers[cat][st]) subtypeLayers[cat][st] = subtypeLayers[cat][st].filter(l => l !== layer);
}

function updateWayWithSegments(originalWayId, segments) {
    const originalWayIdStr = String(originalWayId);
    // Find and remove old segments/original way from all category layers
    ['road', 'footway', 'barrier'].forEach(cat => {
        const layerGroup = geoLayers[cat];
        if (!layerGroup) return;

        // Match the way and its "<id>:n" segments. Hidden or filtered-out
        // layers are only in subtypeLayers, so search both.
        const toRemove = new Set();
        const match = l => {
            const sid = String(l._featureId || '');
            if (sid === originalWayIdStr || sid.startsWith(originalWayIdStr + ':')) toRemove.add(l);
        };
        layerGroup.eachLayer(match);
        Object.values(subtypeLayers[cat]).forEach(layers => layers.forEach(match));

        toRemove.forEach(l => removeWayLayer(cat, l));
    });

    let firstLayer = null;
    segments.forEach(f => {
        const cat = f.properties.category;
        const layerGroup = geoLayers[cat];
        if (!layerGroup) return;

        L.geoJSON(f, {
            style: () => STYLES[cat],
            onEachFeature: (feature, layer) => {
                setupWayLayer(feature, layer, cat);
                if (!firstLayer) firstLayer = layer;
            }
        }).eachLayer(l => l.addTo(layerGroup)); // Add individual layers, not the group
    });
    filterLayers(document.getElementById('feature-search')?.value || '');
    return firstLayer;
}

// ── Annotation-store metadata parsing ───────────────────────────────────────
// Shared by initial load, metadata refresh and single-way reload.

function _parseWayList(list) {
    return (list || []).map(d => typeof d === 'object' ? d : { id: d, category: 'unknown', label: '' });
}

function _parseDeletedNodes(dn) {
    dn = dn || [];
    if (Array.isArray(dn)) return dn;
    return Object.entries(dn).flatMap(([wid, nids]) => nids.map(nid => ({ way_id: +wid, node_id: nid })));
}

function _parseTagOverrides(annData) {
    const tagOvMap = annData.tag_overrides || {};
    const tagOvMeta = annData.tag_override_meta || {};
    // Server keys overrides by string way id; tagOverrides.id is numeric, so compare via String(id).
    return Object.entries(tagOvMap).map(([sid, tags]) => ({
        id: +sid,
        category: tagOvMeta[sid]?.category || 'unknown',
        label: tagOvMeta[sid]?.label || '',
        tags,
    }));
}

function _buildChangeLog(annData, deletedWaysList, deletedNodesList, tagOverridesList) {
    const rawChangeLog = (annData.change_log && annData.change_log.length > 0) ? annData.change_log : null;
    const addedNodes = annData.added_nodes || [];
    if (rawChangeLog) {
        const wayMap = new Map(deletedWaysList.map(d => [d.id, d]));
        const tagMap = new Map(tagOverridesList.map(d => [String(d.id), d]));
        const nodePosOverrides = annData.node_position_overrides || {};
        const addedNodeMap = new Map(addedNodes.map(a => [a.id, a]));
        const sorted = [...rawChangeLog].sort((a, b) => (a.ts || 0) - (b.ts || 0));
        return sorted.flatMap(e => {
            if (e.type === 'way') { const d = wayMap.get(e.id); return d ? [{ type: 'way', ts: e.ts, ...d }] : []; }
            if (e.type === 'tag') { const d = tagMap.get(String(e.id)); return d ? [{ type: 'tag', ts: e.ts, ...d }] : []; }
            if (e.type === 'node') {
                const d = deletedNodesList.find(n => n.way_id === e.way_id && n.node_id === e.node_id);
                return d ? [{ type: 'node', ts: e.ts, ...d }] : [];
            }
            if (e.type === 'move') {
                return nodePosOverrides[String(e.id)] ? [{ type: 'move', ts: e.ts, id: e.id, category: e.category || 'unknown', label: e.label || '' }] : [];
            }
            if (e.type === 'split') {
                return [{ type: 'split', ts: e.ts, way_id: e.way_id, node_id: e.node_id }];
            }
            if (e.type === 'add_node') {
                return addedNodeMap.has(e.node_id) ? [{ type: 'add_node', ts: e.ts, way_id: e.way_id, node_id: e.node_id }] : [];
            }
            return [];
        });
    }
    const splits = annData.split_ways || {};
    const splitItems = Object.entries(splits).flatMap(([wid, nids]) => nids.map(nid => ({ type: 'split', way_id: +wid, node_id: nid })));
    return [
        ...deletedWaysList.map(d => ({ type: 'way', ...d })),
        ...deletedNodesList.map(d => ({ type: 'node', ...d })),
        ...tagOverridesList.map(d => ({ type: 'tag', ...d })),
        ...splitItems,
        ...addedNodes.map(a => ({ type: 'add_node', way_id: a.way_id, node_id: a.id })),
    ];
}

// Parses an /api/annotations response into deletedWays/deletedNodes/
// tagOverrides/hiddenWays (and changeLog unless `withChangeLog` is false).
// Leaves `annotations` alone; see applyAnn.
function applyAnnData(annData, { withChangeLog = true } = {}) {
    deletedWays = _parseWayList(annData.deleted_ways);
    deletedNodes = _parseDeletedNodes(annData.deleted_nodes);
    tagOverrides = _parseTagOverrides(annData);
    hiddenWays = _parseWayList(annData.hidden_ways);
    hiddenWayIds = new Set(hiddenWays.map(d => d.id));
    if (withChangeLog) {
        changeLog = _buildChangeLog(annData, deletedWays, deletedNodes, tagOverrides);
    }
}

// applyAnnData plus `annotations` itself, its baselines and the side panels.
function applyAnn(annData) {
    annotations = annData.annotations || [];
    snapshotAnnBaselines();
    applyAnnData(annData);
    renderAnnotationLayer();
    renderAnnotationList();
    renderChangesPanel();
    renderHiddenPanel();
}

async function refreshMetadata(filename) {
    try {
        // Way edits don't touch annotations; keep their layers and _layer refs.
        applyAnnData(await fetchAnnotations(filename));
        renderAnnotationList();
        renderChangesPanel();
        renderHiddenPanel();
    } catch (err) {
        console.error('Failed to refresh metadata:', err);
    }
}

let _mapDataToken = 0;

async function loadMapData(filename, { preserveView = false, silent = false } = {}) {
    deselectCurrent();
    const token = ++_mapDataToken;
    if (!silent) setStatus('Loading…', 'text-warning');
    redoStack = [];

    try {
        const [geojson, annData] = await Promise.all([
            fetchMapData(filename), fetchAnnotations(filename, { report: false }),
        ]);
        if (token !== _mapDataToken) return;

        const oldGeoLayers = { ...geoLayers };

        currentClickedLayer = null;
        currentClickedFeature = null;

        const byCategory = { road: [], footway: [], barrier: [], waypoint: [], crossroad: [] };
        geojson.features.forEach(f => {
            const cat = f.properties.category;
            if (cat in byCategory) byCategory[cat].push(f);
        });

        // Pre-compute hidden way IDs before building layers
        const hiddenIds = new Set(_parseWayList(annData.hidden_ways).map(d => String(d.id).split(':')[0]));

        // Reset subtype state for fresh load
        ['road', 'footway', 'barrier', 'crossroad'].forEach(cat => {
            subtypeLayers[cat] = {};
            subtypeFilters[cat] = {};
        });

        // Remove old layers before adding new ones
        Object.values(oldGeoLayers).forEach(l => l && map.removeLayer(l));
        drawnItems.clearLayers();
        document.getElementById('planner-show-grid').checked = false; // its overlay was just removed

        // Fit before the layers go on the map, so each is projected once, not at the old zoom and again here.
        if (!preserveView) {
            const bounds = L.latLngBounds([]);
            const walk = c => typeof c[0] === 'number' ? bounds.extend([c[1], c[0]]) : c.forEach(walk);
            [...byCategory.road, ...byCategory.footway, ...byCategory.waypoint]
                .forEach(f => walk(f.geometry.coordinates));
            if (bounds.isValid()) map.fitBounds(bounds, { padding: [20, 20] });
        }

        ['road', 'footway', 'barrier', 'crossroad'].forEach(cat => {
            const features = cat === 'barrier'
                ? [
                    ...byCategory[cat].filter(f => !f.properties.is_node),
                    ...byCategory[cat].filter(f => f.properties.is_node),
                ]
                : byCategory[cat];

            const layerOpts = {
                style: () => STYLES[cat],
                onEachFeature: (feature, layer) => setupWayLayer(feature, layer, cat),
            };

            geoLayers[cat] = L.geoJSON({ type: 'FeatureCollection', features }, layerOpts);
            if (hiddenIds.size > 0) {
                const toHide = [];
                geoLayers[cat].eachLayer(l => {
                    const origId = String(l._featureId).split(':')[0];
                    if (hiddenIds.has(origId) || hiddenIds.has(String(l._featureId))) toHide.push(l);
                });
                toHide.forEach(l => geoLayers[cat].removeLayer(l));
            }
            const cb = document.querySelector(`[data-layer="${cat}"]`);
            if (cb && cb.checked) geoLayers[cat].addTo(map);
            if (cat !== 'crossroad') renderSubtypeFilters(cat);
        });

        geoLayers.waypoint = L.geoJSON(
            { type: 'FeatureCollection', features: byCategory.waypoint },
            {
                pointToLayer: (_, latlng) => L.circleMarker(latlng, STYLES.waypoint),
                onEachFeature: (feature, layer) => {
                    layer.on('click', e => {
                        if (currentAppMode !== 'viewer') return;
                        L.DomEvent.stopPropagation(e);
                        if (currentMode === 'view') {
                            selectWay(feature, layer, 'waypoint');
                        }
                    });
                    layer.on('contextmenu', e => {
                        if (currentAppMode !== 'viewer') return;
                        L.DomEvent.stopPropagation(e);
                        L.DomEvent.preventDefault(e);
                    });
                },
            }
        );
        const wpCb = document.querySelector(`[data-layer="waypoint"]`);
        if (wpCb && wpCb.checked) geoLayers.waypoint.addTo(map);

        applyAnn(annData);

        currentFile = filename;
        document.getElementById('export-btn').disabled = false;
        document.getElementById('export-geojson-btn').disabled = false;
        if (!STATIC_BASE) setPlannerAvailable(true);
        if (annData._error) setStatus(`Loaded: ${filename}. ${annData._error}`, 'text-danger');
        else setStatus(`Loaded: ${filename}`, 'text-success');
        if (plannerMode) plannerMode.refreshBlocked();
    } catch (err) {
        if (token === _mapDataToken) setStatus(`Error: ${err.message}`, 'text-danger');
        console.error(err);
    }
}

function setPlannerAvailable(available) {
    const btn = document.querySelector('.app-mode-btn[data-app-mode="planner"]');
    btn.disabled = !available;
    btn.title = available
        ? 'Path planner and mission tool'
        : 'Planning is available only for a loaded, valid .mapdata file';
}

function clearMapData() {
    _mapDataToken++; // a load still in flight must not repopulate the cleared map
    if (currentMode !== 'view') setMode('view');
    deselectCurrent();
    if (plannerMode) plannerMode.clearAll();
    if (currentAppMode === 'planner') setAppMode('viewer');
    setPlannerAvailable(false);

    if (geoLayers.costGrid) {
        map.removeLayer(geoLayers.costGrid);
        geoLayers.costGrid = null;
    }
    const showGridCheckbox = document.getElementById('planner-show-grid');
    if (showGridCheckbox) showGridCheckbox.checked = false;

    currentFile = "";

    Object.values(geoLayers).forEach(l => {
        if (l) {
            map.removeLayer(l);
        }
    });
    drawnItems.clearLayers();

    ['road', 'footway', 'barrier', 'crossroad', 'waypoint'].forEach(cat => {
        geoLayers[cat] = null;
        if (cat !== 'waypoint') {
            subtypeLayers[cat] = {};
            subtypeFilters[cat] = {};
            renderSubtypeFilters(cat);
        }
    });

    annotations = [];
    annBaselineGeoms = {};
    deletedWays = [];
    deletedNodes = [];
    tagOverrides = [];
    hiddenWays = [];
    hiddenWayIds.clear();
    changeLog = [];
    redoStack = [];

    document.getElementById('file-select').value = "";
    document.getElementById('export-btn').disabled = true;
    document.getElementById('export-geojson-btn').disabled = true;
    document.getElementById('feature-search').value = "";
    
    renderAnnotationList();
    renderChangesPanel();
    renderHiddenPanel();

    setStatus('Map cleared', 'text-secondary');
}

async function _reloadWay(wayId) {
    if (!currentFile) return;

    // Reload via the segments endpoint so all "<id>:n" segment layers of a
    // split way are replaced together.
    const originalWayId = String(wayId).split(':')[0];

    try {
        const data = await fetchWaySegmentsApi(currentFile, originalWayId);
        updateWayWithSegments(originalWayId, data.segments);
        ['road', 'footway', 'barrier'].forEach(c => renderSubtypeFilters(c));
        _enforceLayerOrder();
        clearNodes();
        await _refreshAnnotationsState();

        // Try the exact id, then the original id, then its first ten segments
        let reselected = _reselectFeature(wayId);
        if (!reselected) reselected = _reselectFeature(originalWayId);
        if (!reselected) {
            for (let i = 0; i < 10; i++) {
                if (_reselectFeature(`${originalWayId}:${i}`)) { reselected = true; break; }
            }
        }
        if (!reselected) {
            currentClickedLayer = null;
            currentClickedFeature = null;
            resetProps();
        }
    } catch (err) {
        console.error('Failed to reload way:', err);
        currentClickedLayer = null;
        currentClickedFeature = null;
        resetProps();
    }
}

async function _refreshAnnotationsState() {
    const annData = await fetchAnnotations(currentFile);
    applyAnnData(annData, { withChangeLog: false });
    renderChangesPanel();
    renderHiddenPanel();
}

// Highlights and shows the visible layer for `wayId`; returns it, or null.
function _reselectFeature(wayId) {
    for (const cat of ['road', 'footway', 'barrier', 'crossroad']) {
        const catLayer = geoLayers[cat];
        if (!catLayer) continue;
        let found = null;
        catLayer.eachLayer(layer => { if (String(layer._featureId) === String(wayId)) found = layer; });
        if (found) {
            _highlight(found, cat);
            showProps(found._featureRef.properties, found._featureRef);
            return found;
        }
    }
    return null;
}
