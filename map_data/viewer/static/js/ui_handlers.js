// ── UI Handlers ───────────────────────────────────────────────────────────────

const OSM_NODE_STYLE = { radius: 5, color: '#fff', weight: 2, fillColor: '#f0a500', fillOpacity: 0.9 };
const OSM_NODE_SELECTED_STYLE = { radius: 6, color: '#fff', weight: 2.5, fillColor: '#ff3300', fillOpacity: 1 };

function setStatus(msg, cls = 'text-secondary') {
    const el = document.getElementById('status');
    if (!el) return;
    el.textContent = msg;
    el.className = cls + ' ms-auto';
}

// ── App Mode Switching ───────────────────────────────────────────────────────

document.querySelectorAll('.app-mode-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        setAppMode(btn.dataset.appMode);
    });
});

// Status-line class per app mode; the rest of setAppMode follows from the mode name.
const APP_MODE_STATUS_CLASS = { viewer: 'text-info', planner: 'text-warning', tracker: 'text-success' };

function setAppMode(mode) {
    if (mode === currentAppMode) return;
    currentAppMode = mode;
    const viewer = mode === 'viewer';

    document.querySelectorAll('.app-mode-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.appMode === mode);
    });

    document.getElementById('props-panel').style.display = mode === 'viewer' ? '' : 'none';
    document.getElementById('planner-sidebar-panel').style.display = mode === 'planner' ? 'flex' : 'none';
    document.getElementById('tracker-sidebar-panel').style.display = mode === 'tracker' ? 'flex' : 'none';

    // Includes #gpx-create-btn, which is a .mode-btn too
    document.querySelectorAll('.mode-btn').forEach(btn => btn.disabled = !viewer);

    toggleMapInteractivity(viewer);

    if (viewer) {
        // Restore accessory panels visibility based on their content/state
        renderAnnotationList();
        renderChangesPanel();
        renderHiddenPanel();
    } else {
        // Hide all accessory panels outside viewer mode
        ['ann-panel', 'changes-panel', 'hidden-panel'].forEach(id => {
            const el = document.getElementById(id);
            if (el) el.hidden = true;
        });
        syncUndoButtons();
    }

    if (!viewer) {
        // Leaving whatever viewer edit mode was active, and clear its selection
        if (currentMode !== 'view') setMode('view');
        deselectCurrent();
    }

    if (drawControl) {
        if (viewer && currentMode === 'add') map.addControl(drawControl);
        else map.removeControl(drawControl);
    }

    // Robot visibility follows the layer checkbox in viewer/planner; tracker always shows it.
    const robotCb = document.querySelector('[data-layer="robot"]');
    if (mode !== 'tracker' && robotCb && !robotCb.checked) trackerMode.hideRobot();
    else trackerMode.showRobot();

    plannerMode[mode === 'planner' ? 'enable' : 'disable']();
    trackerMode[mode === 'tracker' ? 'enable' : 'disable']();

    setStatus(`${mode[0].toUpperCase()}${mode.slice(1)} Mode`, APP_MODE_STATUS_CLASS[mode]);

    // Force map resize
    setTimeout(() => map.invalidateSize(), 100);
}

function renderSubtypeFilters(cat) {
    const panel = document.getElementById(`subfilter-${cat}`);
    if (!panel) return;
    const subtypes = Object.keys(subtypeLayers[cat]).sort();
    if (!subtypes.length) { panel.innerHTML = ''; return; }
    panel.innerHTML = subtypes.map(st => {
        const count = (subtypeLayers[cat][st] || []).length;
        const checked = subtypeFilters[cat][st] !== false;
        return `<label class="subtype-row">
      <input type="checkbox" class="st-check"
             data-subtype-cat="${cat}" data-subtype-val="${escHtml(st)}"
             ${checked ? 'checked' : ''}>
      <span>${escHtml(st)}</span>
      <span class="subtype-cnt">${count}</span>
    </label>`;
    }).join('');
    panel.querySelectorAll('[data-subtype-cat]').forEach(cb => {
        cb.addEventListener('change', () =>
            setSubtypeVisible(cb.dataset.subtypeCat, cb.dataset.subtypeVal, cb.checked)
        );
    });
}

// Resets the properties panel to its empty "nothing selected" placeholder,
// without touching the current selection/feature/node state.
function resetProps() {
    document.getElementById('props-content').innerHTML =
        '<span class="text-secondary" style="font-style:italic;">Click a feature to inspect</span>';
}

function _unstyle(layer) {
    const oldCat = layer._osmCat;
    layer.setStyle(oldCat ? STYLES[oldCat] : _annStyle(annotations.find(a => a.id === layer.options?._ann_id)));
}

function deselectCurrent() {
    if (currentClickedLayer) {
        _unstyle(currentClickedLayer);
        currentClickedLayer = null;
    }
    currentClickedFeature = null;
    resetProps();
    clearNodes();
}

// Un-styles the previous selection, then makes `layer` the highlighted
// current selection. Callers follow up with their own showProps/etc.
function _highlight(layer, cat, feature = layer._featureRef) {
    if (currentClickedLayer && currentClickedLayer !== layer) _unstyle(currentClickedLayer);
    layer._osmCat = cat;
    currentClickedLayer = layer;
    currentClickedFeature = feature;
    layer.setStyle(HIGHLIGHT_STYLES[cat]);
}

function selectWay(feature, layer, cat) {
    if (currentClickedLayer === layer) return;
    deselectCurrent();
    _highlight(layer, cat, feature);
    showProps(feature.properties, feature);
}

function selectAnnotation(ann, layer) {
    if (currentClickedLayer === layer) return;
    deselectCurrent();
    _highlight(layer, ann.type === 'path' ? 'path' : 'annotation', null);
    showAnnProps(ann);
}

function showWayContextMenu(feature, layer, latlng, cat) {
    if (currentAppMode !== 'viewer') return;
    // Select it first so sidebar matches
    selectWay(feature, layer, cat);

    const props = feature.properties;
    const entries = [];
    if (['road', 'footway', 'barrier'].includes(props.category) && feature.geometry.type !== 'Point') {
        entries.push([nodeLayer ? '🙈 Hide Nodes' : '👁️ Show Nodes', () => toggleNodes()]);
    }
    entries.push(['✎ Edit Properties', () => openWayEditModal()]);
    if (hiddenWayIds.has(props.id)) {
        entries.push(['👁️ Show Object', () => showWay(props.id)]);
    } else {
        entries.push(['🙈 Hide Object', () => hideCurrentWay()]);
        entries.push(['🗑️ Delete Object', () => deleteCurrentWay()]);
    }
    showMenu(latlng, entries);
}

function showAnnotationContextMenu(ann, layer, latlng) {
    if (currentAppMode !== 'viewer') return;
    // Select it first so sidebar matches
    selectAnnotation(ann, layer);
    showMenu(latlng, [
        ['✎ Edit Properties', () => openAnnEditModal(ann.id)],
        ['🗑️ Delete Annotation', () => removeAnnotationById(ann.id)],
    ]);
}

function showProps(props, feature = null) {
    if (feature !== currentClickedFeature) {
        clearNodes();
        currentClickedFeature = feature;
    }
    const tags = props.tags || {};
    const meta = [
        ['Category', `<span class="badge bg-secondary">${escHtml(props.category || '')}</span>`],
        ['OSM ID', escHtml(String(props.id ?? '—'))],
        ['Role', escHtml(String(props.in_out || '—'))],
    ];
    const rows = [
        ...meta.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`),
        Object.keys(tags).length
            ? Object.entries(tags).map(([k, v]) =>
                `<tr><td>${escHtml(k)}</td><td>${escHtml(String(v))}</td></tr>`
            ).join('')
            : '<tr><td colspan="2" style="color:var(--muted);font-style:italic;">No tags</td></tr>',
    ].join('');
    const el = document.getElementById('props-content');
    el.innerHTML = `<table><tbody>${rows}</tbody></table>`;
    if (feature && ['road', 'footway', 'barrier'].includes(props.category)) {
        if (feature.geometry.type !== 'Point') {
            const label = nodeLayer ? 'Hide Nodes' : 'Show Nodes';
            el.innerHTML += `<button class="btn btn-sm btn-outline-info mt-2"
                               style="font-size:0.72rem;width:100%;"
                               onclick="toggleNodes()">${label}</button>`;
        }
        if (nodeLayer && currentNodes.length) {
            const items = currentNodes.map((n, i) => {
                const firstTag = Object.entries(n.tags || {})[0];
                const hint = firstTag
                    ? `<span class="node-tag-hint">${escHtml(firstTag[0])}: ${escHtml(String(firstTag[1]))}</span>`
                    : '';
                const sel = i === selectedNodeIndex ? ' sel' : '';
                return `<div class="node-list-item${sel}" role="button" tabindex="0" onclick="clickNode(${i})" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();clickNode(${i});}">
          <span class="node-idx">${i + 1}</span>
          <span>${escHtml(String(n.id))}</span>${hint}
        </div>`;
            }).join('');
            el.innerHTML += `<div class="node-list">${items}</div>`;
        }
        const editBtn = document.createElement('button');
        editBtn.className = 'btn btn-sm btn-outline-secondary mt-1';
        editBtn.style.fontSize = '0.72rem';
        editBtn.style.width = '100%';
        editBtn.innerHTML = '&#9998; Edit Properties';
        editBtn.addEventListener('click', () => openWayEditModal());
        el.appendChild(editBtn);

        const isHidden = _wayHidden(props.id);
        const hideShowBtn = document.createElement('button');
        hideShowBtn.className = `btn btn-sm ${isHidden ? 'btn-outline-info' : 'btn-outline-secondary'} mt-1`;
        hideShowBtn.style.fontSize = '0.72rem';
        hideShowBtn.style.width = '100%';
        if (isHidden) {
            hideShowBtn.innerHTML = '&#128065; Show Object';
            hideShowBtn.addEventListener('click', () => showWay(props.id));
            el.appendChild(hideShowBtn);
        } else {
            hideShowBtn.innerHTML = '&#128065; Hide Object';
            hideShowBtn.addEventListener('click', () => hideCurrentWay());
            el.appendChild(hideShowBtn);

            const delBtn = document.createElement('button');
            delBtn.className = 'btn btn-sm btn-outline-danger mt-1';
            delBtn.style.fontSize = '0.72rem';
            delBtn.style.width = '100%';
            delBtn.innerHTML = '&#128465; Delete Object';
            delBtn.addEventListener('click', () => deleteCurrentWay());
            el.appendChild(delBtn);
        }
    }
}

function clearNodes() {
    _nodeLoadToken++; // drops any node fetch still in flight
    if (nodeLayer) { map.removeLayer(nodeLayer); nodeLayer = null; }
    if (osmEditLayer) {
        osmEditLayer.off('mousedown', _onOsmWayDragDown);
        osmEditLayer = null;
    }
    if (osmDragGhost) { map.removeLayer(osmDragGhost); osmDragGhost = null; }
    currentNodes = [];
    nodeMarkers = [];
    midpointMarkers = [];
    selectedNodeIndex = -1;
}

let _nodeLoadToken = 0;

async function loadNodesForEditing(feature, layer) {
    if (!currentFile) return;
    clearNodes();
    const token = ++_nodeLoadToken;
    const wayId = feature.properties.id;
    const el = document.getElementById('props-content');
    el.innerHTML = `<span class="text-secondary" style="font-size:0.8rem;">Loading nodes…</span>`;

    let data;
    try {
        data = await fetchWayNodes(currentFile, wayId);
    } catch (err) {
        if (token !== _nodeLoadToken) return;
        el.innerHTML = `<span class="text-danger" style="font-size:0.8rem;">Failed to load nodes</span>`;
        setStatus('Failed to load nodes', 'text-danger');
        return;
    }
    if (token !== _nodeLoadToken) return;
    currentNodes = data.nodes;

    osmEditLayer = layer;
    layer.on('mousedown', _onOsmWayDragDown);

    // Ghost must be added BEFORE node markers so nodes sit on top in the SVG DOM
    // and receive mousedown events before the ghost does.
    const geomType = feature.geometry.type;
    if (geomType === 'LineString') {
        const latlngs = feature.geometry.coordinates.map(c => [c[1], c[0]]);
        osmDragGhost = L.polyline(latlngs, {
            renderer: handleRenderer(), color: '#000', weight: 15, opacity: 0,
            interactive: true, bubblingMouseEvents: false,
        });
    } else if (geomType === 'Polygon') {
        const ring = feature.geometry.coordinates[0].map(c => [c[1], c[0]]);
        osmDragGhost = L.polygon(ring, {
            renderer: handleRenderer(), color: '#000', weight: 15, opacity: 0, fillOpacity: 0,
            interactive: true, bubblingMouseEvents: false,
        });
    }
    if (osmDragGhost) {
        // The ghost only gets mousedowns on the way body (way drag).
        osmDragGhost.on('mousedown', _onOsmWayDragDown);
        osmDragGhost.addTo(map);
    }

    nodeLayer = L.layerGroup();
    nodeMarkers = currentNodes.map((node, i) => {
        const [marker, hit] = makeHandle(
            [node.lat, node.lon],
            OSM_NODE_STYLE,
            12, 'grab', e => _onOsmNodeDragDown(e, i),
        );
        nodeLayer.addLayer(marker);
        nodeLayer.addLayer(hit); // transparent larger hit target so small nodes are easier to grab
        return marker;
    });

    // Midpoint handles between consecutive nodes for inserting new nodes.
    midpointMarkers = [];
    for (let i = 0; i < currentNodes.length - 1; i++) {
        const a = currentNodes[i], b = currentNodes[i + 1];
        const mlat = (a.lat + b.lat) / 2, mlon = (a.lon + b.lon) / 2;
        const [mp, mpHit] = makeHandle(
            [mlat, mlon],
            { radius: 4, color: '#4af', weight: 1.5, fillColor: '#4af', fillOpacity: 0.7 },
            10, 'crosshair', e => _onMidpointDragDown(e, i),
        );
        nodeLayer.addLayer(mp);
        nodeLayer.addLayer(mpHit);
        midpointMarkers.push(mp);
    }

    nodeLayer.addTo(map);

    const props = feature.properties;
    const tags = props.tags || {};
    const label = tags.highway || tags.barrier || '';
    el.innerHTML = `
    <div style="font-size:0.8rem;color:#aaa;margin-bottom:6px;">
      Editing <span class="badge bg-secondary">${escHtml(props.category)}</span>
      ${label ? `<span class="badge bg-dark ms-1">${escHtml(label)}</span>` : ''}
      <span class="text-secondary ms-1">#${escHtml(String(props.id))}</span>
    </div>
    <div style="font-size:0.75rem;color:var(--muted);">${currentNodes.length} nodes — drag node or way to move</div>`;
    setStatus(`Editing way ${wayId}`, 'text-info');
}

function clickNode(index) {
    const node = currentNodes[index];
    if (!node) return;

    if (selectedNodeIndex >= 0 && nodeMarkers[selectedNodeIndex]) {
        nodeMarkers[selectedNodeIndex].setStyle(OSM_NODE_STYLE);
    }

    selectedNodeIndex = index;

    if (nodeMarkers[index]) {
        nodeMarkers[index].setStyle(OSM_NODE_SELECTED_STYLE);
        nodeMarkers[index].bringToFront();
    }

    document.querySelectorAll('.node-list-item').forEach((el, i) =>
        el.classList.toggle('sel', i === index)
    );

    map.panTo([node.lat, node.lon]);
    showOsmNodeProps(node, index, currentNodes.length);
}

// Paths and open barriers can be split at any node but their two ends.
function _canSplit(index) {
    const wayFeature = currentClickedFeature;
    if (!wayFeature) return false;
    const isPath = ['road', 'footway'].includes(wayFeature.properties.category);
    const isOpenBarrier = wayFeature.properties.category === 'barrier'
        && currentNodes.length >= 2
        && currentNodes[0]?.id !== currentNodes[currentNodes.length - 1]?.id;
    return (isPath || isOpenBarrier) && index > 0 && index < currentNodes.length - 1;
}

function showOsmNodeProps(node, index, total) {
    const canSplit = _canSplit(index);

    const tagRows = Object.entries(node.tags || {})
        .map(([k, v]) => `<tr><td>${escHtml(k)}</td><td>${escHtml(String(v))}</td></tr>`)
        .join('') || '<tr><td colspan="2" style="color:var(--muted);font-style:italic;">No tags</td></tr>';

    let buttons = `
    <div class="d-flex gap-1 mt-2">
      <button class="btn btn-sm btn-outline-secondary" style="font-size:0.72rem;flex:1;"
              onclick="showProps(currentClickedFeature.properties, currentClickedFeature)">
        ← Back
      </button>`;

    if (canSplit) {
        buttons += `
      <button class="btn btn-sm btn-outline-warning" style="font-size:0.72rem;" title="Split Way" aria-label="Split Way"
              data-node-act="split">
        ✂️
      </button>`;
    }

    buttons += `
      <button class="btn btn-sm btn-outline-danger" style="font-size:0.72rem;" title="Delete Node"
              data-node-act="delete">
        &#128465;
      </button>
    </div>`;

    const lat = parseFloat(node.lat).toFixed(7);
    const lon = parseFloat(node.lon).toFixed(7);
    const copyBtn = v => `<button class="btn btn-sm btn-outline-secondary py-0 px-1 ms-1"
        style="font-size:0.62rem;" title="Copy to clipboard"
        onclick="copyToClipboard('${v}')">&#x2398;</button>`;

    const el = document.getElementById('props-content');
    el.innerHTML = `
    <table><tbody>
      <tr><td>Type</td><td><span class="badge bg-secondary">node</span></td></tr>
      <tr><td>OSM ID</td><td>${escHtml(String(node.id))}</td></tr>
      <tr><td>Index</td><td>${index + 1} / ${total}</td></tr>
      <tr><td>Lat</td><td>${lat}${copyBtn(lat)}</td></tr>
      <tr><td>Lon</td><td>${lon}${copyBtn(lon)}</td></tr>
      ${tagRows}
    </tbody></table>
    ${buttons}`;
    // Bound here, not inline: the node ID comes from the file and must not become attribute code.
    el.querySelector('[data-node-act="split"]')?.addEventListener('click',
        () => splitCurrentWay(currentClickedFeature.properties.id, node.id));
    el.querySelector('[data-node-act="delete"]')?.addEventListener('click',
        () => deleteCurrentNode(currentClickedFeature.properties.id, node.id));
}

async function splitCurrentWay(wayId, nodeId) {
    if (!currentFile) return;

    const res = await api('POST', '/api/ways/split', {
        query: { file: currentFile }, body: { way_id: wayId, node_id: nodeId }, readOnlyMsg: 'Editing',
    });
    if (res.ok) {
        redoStack = [];
        const data = await res.json();
        setStatus('Way split successfully', 'text-success');

        const originalWayId = String(wayId).split(':')[0];
        const newLayer = updateWayWithSegments(originalWayId, data.segments);

        // Update selection to the first new segment if it exists
        if (newLayer && newLayer._featureRef) {
            currentClickedLayer = newLayer;
            currentClickedFeature = newLayer._featureRef;
            newLayer._osmCat = newLayer._featureRef.properties.category;
            newLayer.setStyle(HIGHLIGHT_STYLES[newLayer._osmCat]);
            showProps(newLayer._featureRef.properties, newLayer._featureRef);
            clearNodes();
            toggleNodes();
        } else {
            deselectCurrent();
        }

        // Refresh only metadata (changes list, etc.) without map flashing
        refreshMetadata(currentFile);
    } else {
        setStatus('Split failed', 'text-danger');
    }
}

async function toggleNodes() {
    const feature = currentClickedFeature;
    if (!feature) return;
    if (nodeLayer) { clearNodes(); showProps(feature.properties, feature); return; }

    setStatus('Loading nodes…', 'text-secondary');
    const token = ++_nodeLoadToken;
    try {
        const data = await fetchWayNodes(currentFile, feature.properties.id);
        if (token !== _nodeLoadToken || feature !== currentClickedFeature) {
            setStatus('', 'text-secondary');
            return;
        }
        currentNodes = data.nodes;
        nodeMarkers = [];
        nodeLayer = L.layerGroup().addTo(map);
        data.nodes.forEach((node, i) => {
            const marker = L.circleMarker([node.lat, node.lon], OSM_NODE_STYLE).on('click', e => {
                L.DomEvent.stopPropagation(e);
                if (currentMode === 'view') clickNode(i);
            }).on('contextmenu', e => {
                L.DomEvent.stopPropagation(e);
                L.DomEvent.preventDefault(e);
                if (currentMode === 'view') showNodeContextMenu(node, i, e.latlng);
            }).addTo(nodeLayer);
            nodeMarkers.push(marker);
        });

        setStatus('', 'text-secondary');
        showProps(feature.properties, feature);
    } catch (err) {
        if (token === _nodeLoadToken) setStatus(`Node load failed: ${err.message}`, 'text-danger');
    }
}

function showNodeContextMenu(node, index, latlng) {
    const wayFeature = currentClickedFeature;
    if (!wayFeature) return;
    const wayId = wayFeature.properties.id;

    const entries = [];
    if (_canSplit(index)) entries.push(['✂️ Split Way', () => splitCurrentWay(wayId, node.id)]);
    entries.push(['&#128465; Delete Node', () => deleteCurrentNode(wayId, node.id)]);
    showMenu(latlng, entries);
}

function openWayEditModal() {
    const feature = currentClickedFeature;
    if (!feature) return;
    editingWayId = feature.properties.id;
    document.getElementById('way-edit-title').textContent = `Edit Way #${editingWayId}`;
    _renderWayEditProps(feature.properties.tags || {});
    bootstrap.Modal.getOrCreateInstance(document.getElementById('way-edit-modal')).show();
}

function _renderWayEditProps(obj) {
    document.getElementById('way-edit-props').innerHTML =
        Object.entries(obj).map(([k, v]) => kvRow('we', k, String(v))).join('');
}

document.getElementById('way-edit-save')?.addEventListener('click', async () => {
    if (!currentFile || !editingWayId) return;
    const keys = document.querySelectorAll('#way-edit-props .we-key');
    const vals = document.querySelectorAll('#way-edit-props .we-val');
    const tags = {};
    keys.forEach((el, i) => {
        const k = el.value.trim();
        if (k) tags[k] = vals[i].value.trim();
    });
    const cat = currentClickedFeature?.properties?.category ?? 'unknown';
    const lbl = currentClickedFeature?.properties?.tags?.highway
        || currentClickedFeature?.properties?.tags?.barrier || '';
    const res = await api('PUT', `/api/ways/${editingWayId}/tags`, {
        query: { file: currentFile }, body: { tags, category: cat, label: lbl }, readOnlyMsg: 'Editing',
    });
    if (!res.ok) { setStatus(`Save failed: ${await errorText(res)}`, 'text-danger'); return; }
    redoStack = [];
    bootstrap.Modal.getOrCreateInstance(document.getElementById('way-edit-modal')).hide();
    const existingIdx = changeLog.findIndex(c => c.type === 'tag' && String(c.id) === String(editingWayId));
    if (existingIdx >= 0) changeLog.splice(existingIdx, 1);
    changeLog.push({ type: 'tag', id: editingWayId, category: cat, label: lbl, tags: { ...tags } });
    await _reloadWay(editingWayId);
    setStatus(`Tags saved for way ${editingWayId}`, 'text-success');
    renderChangesPanel();
});

document.getElementById('way-edit-add-prop-btn')?.addEventListener('click', () => {
    document.getElementById('way-edit-props').insertAdjacentHTML('beforeend', kvRow('we'));
});

async function undoTagOverride(wayId) {
    if (!currentFile) return;
    const res = await api('DELETE', `/api/ways/${wayId}/tags`, { query: { file: currentFile }, readOnlyMsg: 'Editing' });
    if (res.ok) {
        changeLog = changeLog.filter(c => !(c.type === 'tag' && String(c.id) === String(wayId)));
        tagOverrides = tagOverrides.filter(t => String(t.id) !== String(wayId));
        await _reloadWay(wayId);
        renderChangesPanel();
    }
    return res.ok;
}

async function deleteCurrentWay() {
    const feature = currentClickedFeature;
    if (!feature || !currentFile) return;
    const wayId = feature.properties.id;
    const cat = feature.properties.category;
    const tags = feature.properties.tags || {};
    const label = tags.highway || tags.barrier || '';
    const res = await api('DELETE', `/api/ways/${wayId}`, {
        query: { file: currentFile }, body: { category: cat, label }, readOnlyMsg: 'Editing',
    });
    if (!res.ok) { setStatus('Delete failed', 'text-danger'); return; }
    redoStack = [];
    if (currentClickedLayer && geoLayers[cat]) removeWayLayer(cat, currentClickedLayer);
    currentClickedLayer = null;
    currentClickedFeature = null;
    clearNodes();
    if (!deletedWays.some(d => d.id === wayId)) {
        deletedWays.push({ id: wayId, category: cat, label });
        changeLog.push({ type: 'way', id: wayId, category: cat, label });
    }
    renderChangesPanel();
    renderHiddenPanel();
    resetProps();
    setStatus(`Deleted way ${wayId}`, 'text-success');
}

async function deleteCurrentNode(wayId, nodeId) {
    if (!currentFile) return;
    const res = await api('DELETE', '/api/way_node', {
        query: { file: currentFile, way_id: wayId, node_id: nodeId }, readOnlyMsg: 'Editing',
    });
    if (!res.ok) { setStatus('Delete failed', 'text-danger'); return; }
    redoStack = [];
    changeLog.push({ type: 'node', way_id: wayId, node_id: nodeId });
    await _reloadWay(wayId);
    if (currentClickedFeature) await toggleNodes();
    setStatus('Node deleted', 'text-success');
}

async function hideCurrentWay() {
    const feature = currentClickedFeature;
    if (!feature || !currentFile) return;
    const wayId = feature.properties.id;
    const cat = feature.properties.category;
    const tags = feature.properties.tags || {};
    const label = tags.highway || tags.barrier || '';
    const res = await api('PUT', `/api/ways/${wayId}/hide`, {
        query: { file: currentFile }, body: { category: cat, label }, readOnlyMsg: 'Editing',
    });
    if (!res.ok) { setStatus('Hide failed', 'text-danger'); return; }
    if (currentClickedLayer && geoLayers[cat]) {
        // Kept in subtypeLayers so Show can bring it back; drop the highlight
        currentClickedLayer.setStyle(STYLES[cat]);
        geoLayers[cat].removeLayer(currentClickedLayer);
    }
    currentClickedLayer = null;
    currentClickedFeature = null;
    clearNodes();
    if (!hiddenWays.some(d => d.id === wayId)) {
        hiddenWays.push({ id: wayId, category: cat, label });
        hiddenWayIds.add(wayId);
    }
    renderChangesPanel();
    renderHiddenPanel();
    resetProps();
    setStatus(`Hidden way ${wayId}`, 'text-success');
}

async function showWay(wayId) {
    if (!currentFile) return;
    const origId = String(wayId).split(':')[0];
    const res = await api('PUT', `/api/ways/${wayId}/show`, { query: { file: currentFile }, readOnlyMsg: 'Editing' });
    if (res.ok) {
        hiddenWays = hiddenWays.filter(d => String(d.id).split(':')[0] !== origId && d.id !== wayId);
        hiddenWayIds.delete(wayId);
        hiddenWayIds.delete(origId);
        hiddenWayIds.delete(Number(origId));
        await _reloadWay(wayId);
        renderHiddenPanel();
        renderChangesPanel();
    }
}

async function focusFeatureById(wayId) {
    // Search visible layers first
    const shown = _reselectFeature(wayId);
    if (shown) {
        try { map.fitBounds(shown.getBounds(), { maxZoom: 18, padding: [40, 40] }); } catch (_) { }
        return;
    }
    // Search hidden layers still tracked in subtypeLayers
    for (const cat of ['road', 'footway', 'barrier']) {
        for (const layers of Object.values(subtypeLayers[cat])) {
            const found = layers.find(l => String(l._featureId) === String(wayId));
            if (found) {
                if (found._featureRef) {
                    currentClickedFeature = found._featureRef;
                    showProps(found._featureRef.properties, found._featureRef);
                }
                try { map.fitBounds(found.getBounds(), { maxZoom: 18, padding: [40, 40] }); } catch (_) { }
                return;
            }
        }
    }
    // Fall back to API for deleted ways
    if (!currentFile) return;
    try {
        const res = await fetchWayApi(currentFile, wayId);
        if (!res.ok) return;
        const feature = await res.json();
        showProps(feature.properties, feature);
        map.fitBounds(L.geoJSON(feature).getBounds(), { maxZoom: 18, padding: [40, 40] });
    } catch (_) { } // the static demo refuses the lookup (and says so); a failed one shows nothing
}

// Panel rows are built with DOM APIs, not inline onclick strings, so IDs and
// labels from the annotation store never become executable attribute code.
function _buildPanelRow({ itemClass, idClass, labelHtml, idHtml, focusId, btnClass, btnTitle, btnHtml, onBtnClick }) {
    const row = document.createElement('div');
    row.className = itemClass;
    row.style.cursor = 'pointer';
    row.setAttribute('role', 'button');
    row.setAttribute('tabindex', '0');
    row.addEventListener('click', () => focusFeatureById(focusId));
    row.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            focusFeatureById(focusId);
        }
    });

    const info = document.createElement('div');
    info.innerHTML = `<span>${labelHtml}</span><br><span class="${idClass}">${idHtml}</span>`;
    row.appendChild(info);

    const btn = document.createElement('button');
    btn.className = btnClass;
    btn.style.fontSize = '0.7rem';
    btn.title = btnTitle;
    btn.setAttribute('aria-label', btnTitle);
    btn.innerHTML = btnHtml;
    btn.addEventListener('click', e => { e.stopPropagation(); onBtnClick(); });
    row.appendChild(btn);
    return row;
}

// A map with ~1000 deleted ways makes a ~1000-row list that every edit rebuilt and relaid out.
// Rows are built PANEL_BATCH at a time, the next batch when the list is scrolled near its end.
const PANEL_BATCH = 100;
function _fillPanelList(list, items, buildRow) {
    const body = list.parentElement; // the scrolling .bottom-panel-body
    const keep = body.scrollTop;
    let shown = 0;
    const more = () => items.slice(shown, shown += PANEL_BATCH).forEach(d => list.appendChild(buildRow(d)));
    list.textContent = '';
    more();
    body.onscroll = () => {
        if (shown < items.length && body.scrollTop + body.clientHeight > body.scrollHeight - 100) more();
    };
    // A rebuilt list the user had scrolled down keeps its position.
    while (keep && shown < items.length && body.scrollHeight < keep + body.clientHeight) more();
}

function renderChangesPanel() {
    const panel = document.getElementById('changes-panel');
    const list = document.getElementById('changes-list');
    const count = document.getElementById('changes-count');
    syncUndoButtons();
    if (!panel || !list || !count) return;
    if (!changeLog.length || currentAppMode === 'planner') { panel.hidden = true; return; }
    panel.hidden = false;
    // Count what is listed, so an entry type without a row cannot inflate it.
    const items = changeLog.filter(d => CHANGE_TYPES[d.type]).reverse();
    count.textContent = `(${items.length})`;
    _fillPanelList(list, items, _changeRow);
}

function _changeRow(d) {
    const wayId = d.id || d.way_id;
    const catLabel = escHtml(d.category) + (d.label ? ' · ' + escHtml(d.label) : '');
    const base = {
        itemClass: 'change-item',
        idClass: 'change-id',
        focusId: wayId,
        btnClass: 'btn btn-sm btn-outline-warning py-0 px-1',
        btnHtml: '&#8617;',
    };
    let row = null;
    if (d.type === 'way') row = _buildPanelRow({
        ...base, labelHtml: `del ${catLabel}`, idHtml: `#${escHtml(d.id)}`,
        btnTitle: 'Undo deletion', onBtnClick: () => undoWayDeletion(wayId),
    });
    if (d.type === 'node') row = _buildPanelRow({
        ...base, labelHtml: 'del node in way',
        idHtml: `#${escHtml(d.node_id)} &rarr; #${escHtml(d.way_id)}`,
        btnTitle: 'Undo deletion', onBtnClick: () => undoNodeDeletion(wayId, d.node_id),
    });
    if (d.type === 'tag') row = _buildPanelRow({
        ...base, labelHtml: `edit ${catLabel}`, idHtml: `#${escHtml(d.id)}`,
        btnTitle: 'Undo tag edit', onBtnClick: () => undoTagOverride(wayId),
    });
    if (d.type === 'move') row = _buildPanelRow({
        ...base, labelHtml: `move ${catLabel}`, idHtml: `#${escHtml(d.id)}`,
        btnTitle: 'Undo move', onBtnClick: () => undoWayNodeMoves(wayId),
    });
    if (d.type === 'split') row = _buildPanelRow({
        ...base, labelHtml: 'split way',
        idHtml: `#${escHtml(d.way_id)} @ node #${escHtml(d.node_id)}`,
        btnTitle: 'Undo split', onBtnClick: () => undoWaySplit(wayId, d.node_id),
    });
    if (d.type === 'add_node') row = _buildPanelRow({
        ...base, labelHtml: 'add node in way',
        idHtml: `#${escHtml(d.node_id)} &rarr; #${escHtml(d.way_id)}`,
        btnTitle: 'Undo node addition', onBtnClick: () => undoNodeAddition(wayId, d.node_id),
    });
    return row;
}

async function undoWaySplit(wayId, nodeId) {
    if (!currentFile) return;
    const res = await api('DELETE', '/api/ways/split', {
        query: { file: currentFile, way_id: wayId, node_id: nodeId }, readOnlyMsg: 'Editing',
    });
    if (res.ok) {
        const data = await res.json();
        setStatus('Split reverted', 'text-success');

        const newLayer = updateWayWithSegments(wayId, data.segments);

        // If the split was focused, update focus to the merged way
        if (currentClickedFeature && (String(currentClickedFeature.properties.id) === String(wayId) || String(currentClickedFeature.properties.id).startsWith(String(wayId) + ':'))) {
            if (newLayer && newLayer._featureRef) {
                currentClickedLayer = newLayer;
                currentClickedFeature = newLayer._featureRef;
                newLayer._osmCat = newLayer._featureRef.properties.category;
                newLayer.setStyle(HIGHLIGHT_STYLES[newLayer._osmCat]);
                showProps(newLayer._featureRef.properties, newLayer._featureRef);
            } else {
                currentClickedLayer = null;
                currentClickedFeature = null;
                resetProps();
            }
            clearNodes();
        }

        // Refresh only metadata (changes list, etc.) without map flashing
        await refreshMetadata(currentFile);
    } else {
        setStatus('Undo failed', 'text-danger');
    }
    return res.ok;
}

function renderHiddenPanel() {
    const panel = document.getElementById('hidden-panel');
    const list = document.getElementById('hidden-list');
    const count = document.getElementById('hidden-count');
    if (!panel || !list || !count) return;
    if (!hiddenWays.length || currentAppMode === 'planner') { panel.hidden = true; return; }
    panel.hidden = false;
    count.textContent = `(${hiddenWays.length})`;
    list.textContent = '';
    [...hiddenWays].reverse().forEach(d => {
        list.appendChild(_buildPanelRow({
            itemClass: 'change-item',
            idClass: 'change-id',
            focusId: d.id,
            labelHtml: escHtml(d.category) + (d.label ? ' · ' + escHtml(d.label) : ''),
            idHtml: `#${escHtml(d.id)}`,
            btnClass: 'btn btn-sm btn-outline-info py-0 px-1',
            btnTitle: 'Show object',
            btnHtml: '&#128065;',
            onBtnClick: () => showWay(d.id),
        }));
    });
}

async function undoWayDeletion(wayId) {
    if (!currentFile) return;
    const res = await api('PUT', `/api/ways/${wayId}/restore`, { query: { file: currentFile }, readOnlyMsg: 'Editing' });
    if (res.ok) {
        changeLog = changeLog.filter(c => !(c.type === 'way' && c.id === wayId));
        await _reloadWay(wayId);
    }
    return res.ok;
}

async function undoNodeDeletion(wayId, nodeId) {
    if (!currentFile) return;
    const res = await api('PUT', '/api/way_node/restore', {
        query: { file: currentFile, way_id: wayId, node_id: nodeId }, readOnlyMsg: 'Editing',
    });
    if (res.ok) {
        changeLog = changeLog.filter(c => !(c.type === 'node' && String(c.way_id) === String(wayId) && c.node_id === nodeId));
        await _reloadWay(wayId);
    }
    return res.ok;
}

async function undoNodeAddition(wayId, nodeId) {
    if (!currentFile) return;
    const res = await api('DELETE', '/api/way_node', {
        query: { file: currentFile, way_id: wayId, node_id: nodeId }, readOnlyMsg: 'Editing',
    });
    if (res.ok) {
        changeLog = changeLog.filter(c => !(c.type === 'add_node' && c.way_id === wayId && c.node_id === nodeId));
        await _reloadWay(wayId);
        await refreshMetadata(currentFile);
    }
    return res.ok;
}

async function undoWayNodeMoves(wayId) {
    if (!currentFile) return;
    // Pass original way ID to backend, but use virtual ID for local state
    const originalWayId = String(wayId).split(':')[0];
    const res = await api('DELETE', '/api/way_nodes/move', {
        query: { file: currentFile, way_id: originalWayId }, readOnlyMsg: 'Editing',
    });
    if (res.ok) {
        changeLog = changeLog.filter(c => !(c.type === 'move' && String(c.id) === String(wayId)));
        await _reloadWay(wayId);
    }
    return res.ok;
}

// ── Keyboard undo/redo ───────────────────────────────────────────────────────
// Undo reverts the newest changeLog entry through its panel revert function;
// first it snapshots, from the annotation store, what redo needs to replay the
// original forward API call. Any new edit clears redoStack.
// Per entry type: `undo` reverts it, `redo(f, e, ann, posOv)` returns the
// forward replay (or null), with `f` the filename snapshotted at undo time.
const CHANGE_TYPES = {
    way: {
        label: 'way deletion', undo: e => undoWayDeletion(e.id),
        redo: (f, e) => () => api('DELETE', `/api/ways/${e.id}`, {
            query: { file: f }, body: { category: e.category, label: e.label }, readOnlyMsg: 'Editing',
        }),
    },
    node: {
        label: 'node deletion', undo: e => undoNodeDeletion(e.way_id, e.node_id),
        redo: (f, e) => () => api('DELETE', '/api/way_node', {
            query: { file: f, way_id: e.way_id, node_id: e.node_id }, readOnlyMsg: 'Editing',
        }),
    },
    tag: {
        label: 'tag edit', undo: e => undoTagOverride(e.id),
        redo: (f, e, ann) => {
            const tags = e.tags || ann.tag_overrides?.[String(e.id)] || {};
            return () => api('PUT', `/api/ways/${e.id}/tags`, {
                query: { file: f }, body: { tags, category: e.category, label: e.label }, readOnlyMsg: 'Editing',
            });
        },
    },
    move: {
        label: 'node move', undo: e => undoWayNodeMoves(e.id),
        redo: (f, e, ann, posOv) => {
            const nodes = Object.entries(posOv).map(([id, p]) => ({ id: +id, lat: p.lat, lon: p.lon }));
            return () => moveWayNodesApi(f, e.id, nodes, e.category, e.label);
        },
    },
    split: {
        label: 'way split', undo: e => undoWaySplit(e.way_id, e.node_id),
        redo: (f, e) => () => api('POST', '/api/ways/split', {
            query: { file: f }, body: { way_id: e.way_id, node_id: e.node_id }, readOnlyMsg: 'Editing',
        }),
    },
    add_node: {
        label: 'node addition', undo: e => undoNodeAddition(e.way_id, e.node_id),
        redo: (f, e, ann, posOv) => {
            const a = (ann.added_nodes || []).find(n => n.id === e.node_id);
            if (!a) return null;
            const pos = posOv[String(e.node_id)] || a; // a later drag of the new node wins
            return () => api('POST', '/api/way_node', {
                query: { file: f, way_id: e.way_id },
                body: { after_node_id: a.after_node_id, lat: pos.lat, lon: pos.lon },
                readOnlyMsg: 'Editing',
            });
        },
    },
};
let _undoBusy = false; // serialises held-down/repeated shortcuts

async function _redoFor(e) {
    const f = currentFile;
    const ann = await fetchAnnotations(f);
    const baseId = String(e.id ?? e.way_id).split(':')[0];
    const posOv = ann.node_position_overrides?.[baseId] || {};
    const run = CHANGE_TYPES[e.type]?.redo(f, e, ann, posOv);
    return run ? { type: e.type, label: CHANGE_TYPES[e.type].label, wayId: e.id ?? e.way_id, run } : null;
}

async function undoLastChange() {
    const e = changeLog[changeLog.length - 1];
    if (!currentFile || !e) { setStatus('Nothing to undo', 'text-secondary'); return; }
    const redo = await _redoFor(e);
    const ok = await CHANGE_TYPES[e.type]?.undo(e);
    if (!ok) { setStatus('Undo failed', 'text-danger'); return; }
    if (redo) redoStack.push(redo);
    setStatus(`Undid ${CHANGE_TYPES[e.type].label}`, 'text-success');
}

async function redoLastChange() {
    if (!currentFile || !redoStack.length) { setStatus('Nothing to redo', 'text-secondary'); return; }
    const r = redoStack[redoStack.length - 1];
    const res = await r.run();
    if (!res || !res.ok) { setStatus('Redo failed', 'text-danger'); return; }
    redoStack.pop();
    if (r.type === 'way') {
        // The segments endpoint still returns deleted ways, so drop the layer
        // by hand like deleteCurrentWay does.
        deselectCurrent();
        ['road', 'footway', 'barrier'].forEach(c => {
            const gone = [];
            geoLayers[c]?.eachLayer(l => { if (String(l._featureId) === String(r.wayId)) gone.push(l); });
            gone.forEach(l => removeWayLayer(c, l));
        });
    } else {
        await _reloadWay(r.wayId);
    }
    await refreshMetadata(currentFile); // server change_log is authoritative for order
    setStatus(`Redid ${r.label}`, 'text-success');
}

async function runUndoRedo(fn) {
    if (_undoBusy) return;
    _undoBusy = true;
    try { await fn(); }
    catch (err) { console.error('Undo/redo failed:', err); }
    finally { _undoBusy = false; syncUndoButtons(); }
}

function syncUndoButtons() {
    const viewer = currentAppMode === 'viewer';
    const undo = document.getElementById('undo-btn');
    const redo = document.getElementById('redo-btn');
    if (undo) undo.disabled = !viewer || !changeLog.length;
    if (redo) redo.disabled = !viewer || !redoStack.length;
}

document.getElementById('undo-btn')?.addEventListener('click', () => runUndoRedo(undoLastChange));
document.getElementById('redo-btn')?.addEventListener('click', () => runUndoRedo(redoLastChange));

function showAnnProps(ann) {
    if (currentClickedFeature) {
        clearNodes();
        currentClickedFeature = null;
    }
    const props = ann.properties || {};
    const propRows = Object.entries(props)
        .map(([k, v]) => `<tr><td>${escHtml(k)}</td><td>${escHtml(String(v))}</td></tr>`)
        .join('') || '<tr><td colspan="2" style="color:var(--muted);font-style:italic;">No properties</td></tr>';
    const el = document.getElementById('props-content');
    el.innerHTML =
        `<table><tbody>
       <tr><td>Type</td><td><span class="badge bg-secondary">${escHtml(ann.type || 'obstacle')}</span></td></tr>
       ${propRows}
     </tbody></table>`;
    const editBtn = document.createElement('button');
    editBtn.className = 'btn btn-sm btn-outline-info mt-2';
    editBtn.style.cssText = 'font-size:0.72rem;width:100%;';
    editBtn.innerHTML = '&#9998; Edit Properties';
    editBtn.addEventListener('click', () => openAnnEditModal(ann.id));
    el.appendChild(editBtn);
}

function renderAnnotationList() {
    const panel = document.getElementById('ann-panel');
    const el = document.getElementById('ann-list');
    const count = document.getElementById('ann-count');
    if (!panel || !el || !count) return;
    const addedNodeEntries = changeLog.filter(c => c.type === 'add_node');
    if (!annotations.length && !addedNodeEntries.length || currentAppMode === 'planner') { panel.hidden = true; return; }
    panel.hidden = false;
    count.textContent = `(${annotations.length + addedNodeEntries.length})`;
    el.innerHTML = '';
    annotations.forEach(a => {
        const item = document.createElement('div');
        item.className = 'ann-item';

        const info = document.createElement('div');
        info.innerHTML = `<span>${escHtml(a.type)}</span><br><span class="ann-id">${escHtml(a.id.slice(0, 8))}…</span>`;
        item.appendChild(info);

        const btnGroup = document.createElement('div');
        btnGroup.className = 'd-flex gap-1';

        const revBtn = document.createElement('button');
        revBtn.className = 'btn btn-sm btn-outline-warning py-0 px-1';
        revBtn.style.fontSize = '0.7rem';
        revBtn.title = 'Revert geometry to last loaded state';
        revBtn.setAttribute('aria-label', 'Revert annotation geometry');
        revBtn.innerHTML = '&#8634;';
        revBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            revertAnnotationGeometry(a.id);
        });

        const editBtn = document.createElement('button');
        editBtn.className = 'btn btn-sm btn-outline-info py-0 px-1';
        editBtn.style.fontSize = '0.7rem';
        editBtn.setAttribute('aria-label', 'Edit annotation properties');
        editBtn.innerHTML = '&#9998;';
        editBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            openAnnEditModal(a.id);
        });

        const delBtn = document.createElement('button');
        delBtn.className = 'btn btn-sm btn-outline-danger py-0 px-1';
        delBtn.style.fontSize = '0.7rem';
        delBtn.setAttribute('aria-label', 'Delete annotation');
        delBtn.innerHTML = '&#10005;';
        delBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            removeAnnotationById(a.id);
        });

        btnGroup.appendChild(revBtn);
        btnGroup.appendChild(editBtn);
        btnGroup.appendChild(delBtn);
        item.appendChild(btnGroup);
        el.appendChild(item);
    });
    addedNodeEntries.forEach(d => {
        el.appendChild(_buildPanelRow({
            itemClass: 'ann-item',
            idClass: 'ann-id',
            focusId: d.way_id,
            labelHtml: 'add node to way',
            idHtml: `#${escHtml(d.node_id)} &rarr; #${escHtml(d.way_id)}`,
            btnClass: 'btn btn-sm btn-outline-warning py-0 px-1',
            btnTitle: 'Undo node addition',
            btnHtml: '&#8617;',
            onBtnClick: () => undoNodeAddition(d.way_id, d.node_id),
        }));
    });
}

async function deleteSelectedAnnotation() {
    if (!editSelectedLayer || !currentFile) return;
    const annId = editSelectedLayer.options._ann_id;
    if (!annId) return;
    const res = await api('DELETE', `/api/annotations/${annId}`, {
        query: { file: currentFile }, readOnlyMsg: 'Editing',
    });
    if (res.ok) {
        if (editSelectedLayer.editing) editSelectedLayer.editing.disable();
        drawnItems.removeLayer(editSelectedLayer);
        annotations = annotations.filter(a => a.id !== annId);
        if (currentClickedLayer === editSelectedLayer) {
            currentClickedLayer = null;
            resetProps();
        }
        editSelectedLayer = null;
        renderAnnotationList();
        setStatus('Annotation deleted', 'text-success');
    } else {
        setStatus('Failed to delete annotation', 'text-danger');
    }
}

async function revertAnnotationGeometry(id) {
    if (!currentFile) return;
    const baseline = annBaselineGeoms[id];
    const ann = annotations.find(a => a.id === id);
    if (!baseline || !ann) return;
    if (JSON.stringify(ann.geometry) === JSON.stringify(baseline)) {
        setStatus('Annotation geometry unchanged', 'text-info');
        return;
    }
    try {
        await updateAnnotationApi(currentFile, id, baseline, ann.type, ann.properties);
    } catch (err) {
        setStatus('Failed to revert annotation geometry', 'text-danger');
        return;
    }
    ann.geometry = structuredClone(baseline);
    renderAnnotationLayer();
    renderAnnotationList();
    setStatus('Annotation geometry reverted', 'text-success');
}

async function removeAnnotationById(id) {
    if (!currentFile) return;
    const res = await api('DELETE', `/api/annotations/${id}`, {
        query: { file: currentFile }, readOnlyMsg: 'Editing',
    });
    if (res.ok) {
        if (currentClickedLayer && currentClickedLayer.options && currentClickedLayer.options._ann_id === id) {
            currentClickedLayer = null;
            resetProps();
        }
        annotations = annotations.filter(a => a.id !== id);
        renderAnnotationLayer();
        renderAnnotationList();
        setStatus('Annotation deleted', 'text-success');
    } else {
        setStatus('Failed to delete annotation', 'text-danger');
    }
}

function updateAnnTypeFields() {
    const t = document.getElementById('ann-type-sel').value;
    document.getElementById('ann-obstacle-fields').style.display = t === 'obstacle' ? '' : 'none';
    document.getElementById('ann-path-fields').style.display = t === 'path' ? '' : 'none';
}

function _renderExtraProps(obj) {
    document.getElementById('ann-extra-props').innerHTML =
        Object.entries(obj).map(([k, v]) => kvRow('ep', k, String(v))).join('');
}

function _collectAnnForm() {
    const type = document.getElementById('ann-type-sel').value;
    const props = {};
    if (type === 'path') {
        props.highway = document.getElementById('ann-highway-sel').value;
        const w = parseFloat(document.getElementById('ann-width-inp').value);
        if (!isNaN(w) && w > 0) props.width = w;
    } else {
        props.barrier = document.getElementById('ann-barrier-sel').value;
    }
    document.querySelectorAll('#ann-extra-props .d-flex').forEach(row => {
        const k = row.querySelector('.ep-key').value.trim();
        const v = row.querySelector('.ep-val').value.trim();
        if (k) props[k] = v;
    });
    return { type, props };
}

function openAnnDetailModal(geometry, mode) {
    pendingAnnGeom = geometry;
    editingAnnId = null;
    document.getElementById('ann-detail-title').textContent = 'New Annotation';
    document.getElementById('ann-type-sel').value = mode === 'path' ? 'path' : 'obstacle';
    document.getElementById('ann-type-sel').disabled = false;
    document.getElementById('ann-barrier-sel').value = 'wall';
    document.getElementById('ann-highway-sel').value = 'footway';
    document.getElementById('ann-width-inp').value = '1.5';
    _renderExtraProps({});
    updateAnnTypeFields();
    bootstrap.Modal.getOrCreateInstance(document.getElementById('ann-detail-modal')).show();
}

function openAnnEditModal(annId) {
    const ann = annotations.find(a => a.id === annId);
    if (!ann) return;
    editingAnnId = annId;
    pendingAnnGeom = null;
    document.getElementById('ann-detail-title').textContent = 'Edit Annotation';
    const type = ann.type || 'obstacle';
    document.getElementById('ann-type-sel').value = type;
    document.getElementById('ann-type-sel').disabled = false;
    const props = ann.properties || {};
    if (type === 'path') {
        document.getElementById('ann-highway-sel').value = props.highway || 'footway';
        document.getElementById('ann-width-inp').value = props.width || '1.5';
    } else {
        document.getElementById('ann-barrier-sel').value = props.barrier || 'wall';
    }
    const exclude = type === 'path' ? ['highway', 'width'] : ['barrier'];
    _renderExtraProps(Object.fromEntries(Object.entries(props).filter(([k]) => !exclude.includes(k))));
    updateAnnTypeFields();
    bootstrap.Modal.getOrCreateInstance(document.getElementById('ann-detail-modal')).show();
}

// Adds `filename` to the file picker if it is missing, selects it and loads it.
async function selectAndLoad(filename) {
    const sel = document.getElementById('file-select');
    if (sel) {
        if (![...sel.options].some(o => o.value === filename)) {
            sel.appendChild(new Option(filename, filename));
        }
        sel.value = filename;
    }
    await loadMapData(filename);
}

async function handleMapdataUpload(file) {
    setStatus(`Uploading ${file.name}...`, 'text-info');
    const formData = new FormData();
    formData.append('file', file);
    try {
        const data = await uploadMapdataApi(formData);
        await selectAndLoad(data.filename);
    } catch (err) {
        setStatus(`Upload failed: ${err.message}`, 'text-danger');
    }
}

let pendingGpxFile = null;

function handleGpxMapCreation(file) {
    pendingGpxFile = file;
    const nameInput = document.getElementById('gpx-name-input');
    if (nameInput) {
        nameInput.value = file.name.replace(/\.[^/.]+$/, "").replace(/[^a-zA-Z0-9_\-]/g, "_");
    }
    bootstrap.Modal.getOrCreateInstance(document.getElementById('gpx-upload-modal')).show();
}

document.getElementById('gpx-upload-submit')?.addEventListener('click', async () => {
    const name = document.getElementById('gpx-name-input').value.trim();
    if (!name || !pendingGpxFile) {
        document.getElementById('gpx-name-input').focus();
        return;
    }
    bootstrap.Modal.getOrCreateInstance(document.getElementById('gpx-upload-modal')).hide();
    setStatus('Processing GPX and fetching OSM data... (may take 1–2 min)', 'text-warning');

    const formData = new FormData();
    formData.append('file', pendingGpxFile);
    formData.append('name', name);
    formData.append('options', JSON.stringify(readFetchOptions('gpx')));

    try {
        const data = await uploadGpxApi(formData);
        setStatus(
            `GPX Processed: ${data.roads} roads, ${data.footways} footways, ${data.barriers} barriers`,
            'text-success'
        );
        await selectAndLoad(data.filename);
    } catch (err) {
        setStatus(`GPX processing failed: ${err.message}`, 'text-danger');
    } finally {
        pendingGpxFile = null;
    }
});

document.getElementById('gpx-name-input')?.addEventListener('keydown', e => {
    if (e.key === 'Enter') document.getElementById('gpx-upload-submit').click();
});
