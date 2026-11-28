const $ = (id) => document.getElementById(id);

// Centralized API Client: routes same-origin locally or explicitly to http://127.0.0.1:8000 when hosted on Vercel.
const LOCAL_HOSTNAMES = new Set(['127.0.0.1', 'localhost', '[::1]']);
const LOCAL_BACKEND_ORIGIN = 'http://127.0.0.1:8000';
const CLIENT_HEADER_NAME = 'X-Subtitle-Studio-Client';
const CLIENT_HEADER_VALUE = 'subtitle-studio-web';

const apiClient = {
  isHostedOrigin: !LOCAL_HOSTNAMES.has(window.location.hostname),
  baseUrl: !LOCAL_HOSTNAMES.has(window.location.hostname) ? LOCAL_BACKEND_ORIGIN : '',
  connected: !LOCAL_HOSTNAMES.has(window.location.hostname),

  url(path) {
    const raw = String(path || '');
    if (/^https?:\/\//i.test(raw)) {
      if (this.isHostedOrigin && !raw.startsWith(this.baseUrl)) {
        throw new Error(`Blocked remote media/API target: ${raw}`);
      }
      return raw;
    }
    const cleanPath = raw.startsWith('/') ? raw : `/${raw}`;
    return `${this.baseUrl}${cleanPath}`;
  },

  async checkLocalNetworkPermission() {
    if (!this.isHostedOrigin || !navigator.permissions || !navigator.permissions.query) return 'unknown';
    try {
      const status = await navigator.permissions.query({ name: 'local-network-access' });
      return status.state || 'unknown';
    } catch (_) {
      return 'unknown';
    }
  },

  async _rawFetch(path, options = {}) {
    const targetUrl = this.url(path);
    const headers = new Headers(options.headers || {});
    if (!headers.has(CLIENT_HEADER_NAME)) {
      headers.set(CLIENT_HEADER_NAME, CLIENT_HEADER_VALUE);
    }
    const init = {
      ...options,
      headers,
      mode: this.isHostedOrigin ? 'cors' : (options.mode || 'same-origin'),
      credentials: 'omit',
    };
    if (this.isHostedOrigin) {
      init.targetAddressSpace = 'loopback';
    }
    try {
      return await fetch(targetUrl, init);
    } catch (err) {
      // Retry without Chrome-specific targetAddressSpace if another browser throws TypeError on unknown RequestInit property
      if (init.targetAddressSpace && err instanceof TypeError && /targetAddressSpace/i.test(String(err.message || ''))) {
        const fallbackInit = { ...init };
        delete fallbackInit.targetAddressSpace;
        return await fetch(targetUrl, fallbackInit);
      }
      throw err;
    }
  },

  async requestJson(path, options = {}, { allowDisconnected = false } = {}) {
    if (this.isHostedOrigin && !this.connected && !allowDisconnected) {
      throw new Error('Not connected to local backend. Click "Connect to this computer" to connect to http://127.0.0.1:8000.');
    }
    let res;
    try {
      res = await this._rawFetch(path, options);
    } catch (err) {
      if (this.isHostedOrigin) {
        const permState = await this.checkLocalNetworkPermission();
        this.setConnectionState('disconnected', 'Disconnected');
        if (permState === 'denied') {
          throw new Error(
            'Chrome blocked Local Network Access to http://127.0.0.1:8000. Open site settings in Chrome address bar, allow Local network access, and click Connect again.'
          );
        }
        throw new Error(
          'Cannot reach your local Windows backend at http://127.0.0.1:8000. Start Subtitle Studio locally (run_windows.bat) and allow Chrome Local Network Access if prompted.'
        );
      }
      throw new Error(`Network request failed: ${err.message || err}`);
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = typeof data.detail === 'string' ? data.detail : `Request failed (${res.status})`;
      throw new Error(msg);
    }
    return data;
  },

  getJson(path, opts = {}) {
    return this.requestJson(path, { method: 'GET' }, opts);
  },

  postJson(path, body, opts = {}) {
    return this.requestJson(
      path,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
      opts
    );
  },

  patchJson(path, body, opts = {}) {
    return this.requestJson(
      path,
      { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
      opts
    );
  },

  deleteJson(path, opts = {}) {
    return this.requestJson(path, { method: 'DELETE' }, opts);
  },

  postForm(path, formData, opts = {}) {
    return this.requestJson(path, { method: 'POST', body: formData }, opts);
  },

  async downloadFile(downloadPath, filename) {
    if (this.isHostedOrigin && !this.connected) {
      throw new Error('Not connected to local backend (http://127.0.0.1:8000).');
    }
    const res = await this._rawFetch(downloadPath, { method: 'GET' });
    if (!res.ok) throw new Error(`Export download failed (${res.status})`);
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    try {
      const a = document.createElement('a');
      a.href = objUrl;
      a.download = filename || 'subtitles';
      document.body.appendChild(a);
      a.click();
      a.remove();
    } finally {
      setTimeout(() => URL.revokeObjectURL(objUrl), 1500);
    }
  },

  sendKeepaliveSave(projectId, payload) {
    const savePath = `/api/projects/${encodeURIComponent(projectId)}/save`;
    const targetUrl = this.url(savePath);
    if (!this.isHostedOrigin && navigator.sendBeacon) {
      const ok = navigator.sendBeacon(targetUrl, new Blob([payload], { type: 'application/json' }));
      if (ok) return;
    }
    if (this.isHostedOrigin && !this.connected) return;
    this._rawFetch(savePath, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: payload,
      keepalive: true,
    }).catch(() => {});
  },

  setConnectionState(state, label) {
    const pill = $('connectionPill');
    const dot = $('connectionDot');
    const sideDot = $('sideDot');
    const sideText = $('sideNoteText');
    const banner = $('localConnectBanner');
    const topBtn = $('connectLocalBtn');

    this.connected = state === 'connected';
    pill.classList.toggle('disconnected', state === 'disconnected');
    dot.classList.remove('disconnected', 'connecting');
    sideDot.classList.remove('disconnected', 'connecting');

    if (state === 'disconnected') {
      dot.classList.add('disconnected');
      sideDot.classList.add('disconnected');
    } else if (state === 'connecting') {
      dot.classList.add('connecting');
      sideDot.classList.add('connecting');
    }

    if (label) $('gpuStatusPill').textContent = label;
    if (this.isHostedOrigin) {
      topBtn.classList.remove('hidden');
      topBtn.textContent = this.connected ? 'Reconnect local PC' : 'Connect to this computer';
      topBtn.disabled = state === 'connecting';
      if ($('bannerConnectBtn')) $('bannerConnectBtn').disabled = state === 'connecting';
      banner.classList.toggle('hidden', this.connected);
      sideText.textContent = this.connected
        ? 'Connected to http://127.0.0.1:8000'
        : 'Hosted UI · waiting for local PC';
    } else {
      topBtn.classList.add('hidden');
      banner.classList.add('hidden');
      sideText.textContent = 'Processing stays on this device';
    }
    updateGenerateButtonState();
  },
};

function updateGenerateButtonState() {
  if ($('generateBtn')) {
    $('generateBtn').disabled = !selectedFile || (apiClient.isHostedOrigin && !apiClient.connected);
  }
}

let selectedFile = null;
let currentJob = null;
let currentProjectId = null;
let currentProjectName = '';
let currentProjectDetectedLanguage = '';
let currentDurationSec = 0;
let segments = [];
let pollHandle = null;

let saveDebounceTimer = null;
let hasUnsavedChanges = false;
let isSaving = false;
let latestSaveSeq = 0;
let pendingRenameId = null;
let pendingDeleteId = null;
let allProjectsCache = [];

// Word-level editor & Undo/Redo & Timeline state
let selectedWordLoc = null; // { cueIdx, wordIdx }
let undoStack = [];
let redoStack = [];
let waveformPeaks = [];
let findQuery = '';
let findMatches = [];
let findCursor = -1;

const ENGINE_NOTES = {
  auto_route: 'Routes Marathi -> AI4Bharat IndicConformer ONNX; Hindi & English -> Whisper Large-v3 (no prompt injection); Hinglish -> Whisper-Hindi2Hinglish-Apex (CT2).',
  compare: 'Runs two independent ASR models, preserves both raw transcripts untouched, aligns temporally, and flags disagreements.',
  indic_conformer: 'AI4Bharat IndicConformer ONNX CTC (fp32 CUDA when available). Emits quantized CTC frames & supports acoustic MMS_FA refinement.',
  whisper: 'Whisper Large-v3 CUDA with initial_prompt=None, 0.75s chunk overlap deduplication, and audio-energy VAD safety retry.',
  hinglish_apex: 'Oriserve Whisper-Hindi2Hinglish-Apex (CT2 Whisper-Large-v3-Turbo fine-tune) for conversational Hinglish & Indian-accented English.',
  hinglish_ct2: 'Legacy Whisper-Hindi2Hinglish-Swift (CT2 Whisper-base) retained for baseline comparison.',
};

async function connectToLocalBackend({ userInitiated = false } = {}) {
  $('errorBox').classList.add('hidden');
  apiClient.setConnectionState('connecting', 'Connecting to 127.0.0.1:8000…');
  try {
    if (userInitiated && apiClient.isHostedOrigin) {
      const permState = await apiClient.checkLocalNetworkPermission();
      if (permState === 'denied') {
        throw new Error(
          'Local Network Access is denied in Chrome. Open Chrome site permissions for this URL, allow Local network access, and try again.'
        );
      }
    }

    const h = await apiClient.getJson('/api/health', { allowDisconnected: true });
    if (!h || h.status !== 'ok') {
      throw new Error('Unexpected response from local backend health endpoint.');
    }

    const gpu = h.gpu || {};
    let statusLabel;
    if (gpu.available) {
      const freeMb = gpu.memory_free_mb ?? gpu.memory_total_mb;
      const ortCuda = Array.isArray(h.ort_providers) && h.ort_providers.includes('CUDAExecutionProvider');
      statusLabel = `${gpu.name} · ${freeMb}MB free${ortCuda ? ' · ORT+CT2 CUDA' : ''}`;
      $('deviceBadge').textContent = ortCuda ? 'CUDA (CT2+ORT)' : 'CUDA (CT2)';
    } else {
      statusLabel = `${(h.device || 'cpu').toUpperCase()} mode`;
      $('deviceBadge').textContent = 'CPU MODE';
    }
    apiClient.setConnectionState('connected', `Connected · ${statusLabel}`);

    const data = await apiClient.getJson('/api/config');
    const s = data.settings || {};
    if (s.engine && $('engine').querySelector(`option[value="${s.engine}"]`)) $('engine').value = s.engine;
    if (s.script_mode && $('scriptMode').querySelector(`option[value="${s.script_mode}"]`)) $('scriptMode').value = s.script_mode;
    if (s.audio_enhancement && $('audioEnhancement').querySelector(`option[value="${s.audio_enhancement}"]`)) $('audioEnhancement').value = s.audio_enhancement;
    if (s.max_words_per_line) $('maxWords').value = String(s.max_words_per_line);
    if (s.compute_type) $('computeType').value = s.compute_type;
    if (s.beam_size) $('beamSize').value = String(s.beam_size);
    if (typeof s.vad_filter === 'boolean') $('vadFilter').checked = s.vad_filter;
    if (typeof s.enable_punctuation === 'boolean') $('enablePunctuation').checked = s.enable_punctuation;
    if (typeof s.enable_forced_alignment === 'boolean') $('enableForcedAlignment').checked = s.enable_forced_alignment;
    updateEngineNotice();

    if (window.location.hash && window.location.hash.startsWith('#project=') && !currentProjectId) {
      await routeFromHash();
    } else if (!$('projectsView').classList.contains('hidden')) {
      await loadProjects($('projectSearch').value);
    }
  } catch (err) {
    apiClient.setConnectionState('disconnected', 'Disconnected');
    if ($('localConnectMessage') && apiClient.isHostedOrigin) {
      $('localConnectMessage').textContent = err.message;
    }
    if (userInitiated || !apiClient.isHostedOrigin) {
      showError(err.message, false);
    }
  }
}

async function initConfig() {
  if (apiClient.isHostedOrigin) {
    apiClient.setConnectionState('disconnected', 'Disconnected · Local PC needed');
    return;
  }
  await connectToLocalBackend({ userInitiated: false });
}

function cloneSegments(list) {
  return JSON.parse(JSON.stringify(list || []));
}

function pushUndoSnapshot() {
  undoStack.push({
    segments: cloneSegments(segments),
    selectedWordLoc: selectedWordLoc ? { ...selectedWordLoc } : null,
  });
  if (undoStack.length > 60) undoStack.shift();
  redoStack = [];
  updateUndoButtons();
}

function updateUndoButtons() {
  $('undoBtn').disabled = undoStack.length === 0;
  $('redoBtn').disabled = redoStack.length === 0;
}

function setSaveState(state, label) {
  const el = $('saveStatus');
  el.classList.remove('saving', 'error');
  if (state === 'saving') el.classList.add('saving');
  if (state === 'error') el.classList.add('error');
  el.textContent = label;
}

function buildSavePayload() {
  return {
    segments: segments.map((s, idx) => ({
      index: idx + 1,
      start: Number(s.start) || 0,
      end: Number(s.end) || 0,
      text: String(s.text ?? ''),
      ...(Array.isArray(s.words) ? { words: s.words } : {}),
    })),
    requested_language: $('language').value,
    language: ($('language').value && $('language').value !== 'auto') ? $('language').value : (currentProjectDetectedLanguage || $('language').value),
    script_mode: $('liveScriptMode').value,
    source_candidate: $('liveCandidate').value,
    max_words_per_line: Number($('liveMaxWords').value) || 4,
    settings: {
      audio_enhancement: $('audioEnhancement').value,
      enable_punctuation: $('enablePunctuation').checked,
      enable_forced_alignment: $('enableForcedAlignment').checked,
    },
  };
}

function scheduleAutoSave(delayMs = 600) {
  if (!currentProjectId) return;
  hasUnsavedChanges = true;
  latestSaveSeq += 1;
  setSaveState('saving', 'Saving...');
  if (saveDebounceTimer) clearTimeout(saveDebounceTimer);
  saveDebounceTimer = setTimeout(() => {
    saveDebounceTimer = null;
    performProjectSave();
  }, delayMs);
}

async function performProjectSave() {
  if (!currentProjectId) return true;
  const targetId = currentProjectId;
  const seq = latestSaveSeq;
  isSaving = true;
  setSaveState('saving', 'Saving...');
  try {
    const data = await apiClient.postJson(`/api/projects/${encodeURIComponent(targetId)}/save`, buildSavePayload());

    if (currentProjectId === targetId) {
      $('compareFinalText').textContent = data.final_transcript_text || segments.map(s => s.text).join(' ').trim();
      if (seq === latestSaveSeq) {
        hasUnsavedChanges = false;
        setSaveState('saved', 'Saved');
      } else {
        await performProjectSave();
      }
    }
    return true;
  } catch (err) {
    if (currentProjectId === targetId) {
      hasUnsavedChanges = true;
      setSaveState('error', 'Save failed');
      showError(`Auto-save failed: ${err.message}`, false);
    }
    return false;
  } finally {
    isSaving = false;
  }
}

async function flushPendingSave() {
  if (saveDebounceTimer) {
    clearTimeout(saveDebounceTimer);
    saveDebounceTimer = null;
  }
  if (currentProjectId && hasUnsavedChanges && !isSaving) {
    await performProjectSave();
  }
}

function beaconSaveOnExit() {
  if (!currentProjectId) return;
  if (saveDebounceTimer) {
    clearTimeout(saveDebounceTimer);
    saveDebounceTimer = null;
  }
  if (!hasUnsavedChanges) return;
  apiClient.sendKeepaliveSave(currentProjectId, JSON.stringify(buildSavePayload()));
}

window.addEventListener('pagehide', beaconSaveOnExit);
window.addEventListener('beforeunload', beaconSaveOnExit);
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') beaconSaveOnExit();
});

function releaseMediaHandles() {
  ['videoPlayer', 'audioPlayer'].forEach((id) => {
    const el = $(id);
    try { el.pause(); } catch (_) {}
    if (el.src) {
      el.removeAttribute('src');
      try { el.load(); } catch (_) {}
    }
    el.classList.add('hidden');
  });
  $('mediaPreviewWrap').classList.add('hidden');
}

function setActiveNav(mode) {
  ['navNew', 'navProjects', 'navEditor'].forEach(id => $(id).classList.remove('active'));
  $('projectsView').classList.add('hidden');
  $('setupSection').classList.add('hidden');
  $('progressPanel').classList.add('hidden');
  $('editorPanel').classList.add('hidden');

  if (mode === 'projects') {
    $('navProjects').classList.add('active');
    $('projectsView').classList.remove('hidden');
    $('topEyebrow').textContent = 'PROJECT LIBRARY';
    $('topTitle').textContent = 'Recent Projects';
    $('topSubhead').textContent = 'Manage local subtitle projects stored on this device.';
  } else if (mode === 'editor') {
    $('navEditor').classList.add('active');
    $('editorPanel').classList.remove('hidden');
    $('topEyebrow').textContent = 'SUBTITLE PROJECT EDITOR';
    $('topTitle').textContent = currentProjectName || 'Subtitle editor';
    $('editorProjectTitle').textContent = currentProjectName || 'Subtitle editor & preview';
    $('topSubhead').textContent = 'Word-level subtitle editing & timeline — changes auto-save to project storage.';
  } else {
    $('navNew').classList.add('active');
    $('setupSection').classList.remove('hidden');
    $('topEyebrow').textContent = 'LOCAL TRANSCRIPTION WORKSPACE';
    $('topTitle').textContent = 'Generate subtitles';
    $('topSubhead').textContent = 'Accuracy-first Marathi, Hindi, English, and Hinglish subtitles with acoustic alignment & syntactic phrasing.';
  }
}

async function navigateTo(mode, updateHash = true) {
  await flushPendingSave();
  $('errorBox').classList.add('hidden');
  if (mode === 'projects') {
    if (updateHash) history.replaceState(null, '', '#projects');
    setActiveNav('projects');
    await loadProjects($('projectSearch').value);
  } else if (mode === 'editor' && (currentProjectId || segments.length)) {
    if (updateHash && currentProjectId) history.replaceState(null, '', `#project=${currentProjectId}`);
    setActiveNav('editor');
    drawTimeline();
  } else {
    if (updateHash) history.replaceState(null, '', '#workspace');
    setActiveNav('new');
  }
}

async function routeFromHash() {
  const h = window.location.hash || '';
  if (apiClient.isHostedOrigin && !apiClient.connected) {
    setActiveNav(h === '#projects' ? 'projects' : 'new');
    return;
  }
  if (h.startsWith('#project=')) {
    const pid = decodeURIComponent(h.slice('#project='.length));
    if (pid) {
      await openProject(pid, true, false);
      return;
    }
  }
  if (h === '#projects') {
    await navigateTo('projects', false);
    return;
  }
  setActiveNav('new');
}

window.addEventListener('hashchange', routeFromHash);

$('navNew').addEventListener('click', (e) => { e.preventDefault(); navigateTo('new'); });
$('navProjects').addEventListener('click', (e) => { e.preventDefault(); navigateTo('projects'); });
$('navEditor').addEventListener('click', (e) => { e.preventDefault(); navigateTo('editor'); });
$('projectsNewBtn').addEventListener('click', () => navigateTo('new'));
$('emptyNewBtn').addEventListener('click', () => navigateTo('new'));
$('backToProjectsBtn').addEventListener('click', () => navigateTo('projects'));

let searchTimer = null;
$('projectSearch').addEventListener('input', () => {
  if (searchTimer) clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadProjects($('projectSearch').value), 180);
});

function formatIsoDate(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

function formatDuration(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return '—';
  const total = Math.max(0, Math.round(Number(sec)));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

async function loadProjects(query = '') {
  if (apiClient.isHostedOrigin && !apiClient.connected) {
    allProjectsCache = [];
    renderProjectsTable([], query.trim(), [{ folder: 'Connection', issue: 'Click "Connect to this computer" to load projects from http://127.0.0.1:8000' }]);
    return;
  }
  try {
    const qs = query.trim() ? `?q=${encodeURIComponent(query.trim())}` : '';
    const data = await apiClient.getJson(`/api/projects${qs}`);
    allProjectsCache = data.projects || [];
    renderProjectsTable(allProjectsCache, query.trim(), data.warnings || []);
  } catch (err) {
    showError(err.message, false);
  }
}

function renderProjectsTable(projects, query, warnings) {
  const warnEl = $('projectsWarning');
  if (warnings && warnings.length) {
    warnEl.textContent = warnings.map(w => `${w.folder}: ${w.issue}`).join(' · ');
    warnEl.classList.remove('hidden');
  } else {
    warnEl.classList.add('hidden');
  }

  const emptyEl = $('projectsEmpty');
  const wrapEl = $('projectsTableWrap');
  const body = $('projectsBody');
  body.innerHTML = '';

  if (!projects.length) {
    wrapEl.classList.add('hidden');
    emptyEl.classList.remove('hidden');
    const titleEl = emptyEl.querySelector('strong');
    const descEl = emptyEl.querySelector('p');
    if (query) {
      titleEl.textContent = 'No matching projects';
      descEl.textContent = `No saved projects matched "${query}".`;
    } else {
      titleEl.textContent = 'No projects yet';
      descEl.textContent = 'Create your first subtitle project to get started.';
    }
    return;
  }

  emptyEl.classList.add('hidden');
  wrapEl.classList.remove('hidden');

  projects.forEach(p => {
    const tr = document.createElement('tr');

    const tdName = document.createElement('td');
    const nameEl = document.createElement('span');
    nameEl.className = 'proj-name';
    nameEl.textContent = p.name;
    const subEl = document.createElement('span');
    subEl.className = 'proj-sub';
    subEl.textContent = `Created ${formatIsoDate(p.created_at)} · Opened ${formatIsoDate(p.last_opened_at)}`;
    tdName.appendChild(nameEl);
    tdName.appendChild(subEl);
    tr.appendChild(tdName);

    const tdFile = document.createElement('td');
    tdFile.textContent = p.original_filename || '—';
    tr.appendChild(tdFile);

    const tdLang = document.createElement('td');
    tdLang.textContent = (p.language || p.requested_language || 'auto').toUpperCase();
    tr.appendChild(tdLang);

    const tdDur = document.createElement('td');
    tdDur.textContent = formatDuration(p.duration);
    tr.appendChild(tdDur);

    const tdStatus = document.createElement('td');
    const st = document.createElement('span');
    const hasWarn = p.folder_missing || p.media_missing || p.metadata_corrupted;
    st.className = `status-tag${hasWarn ? ' warn' : ''}`;
    st.textContent = p.folder_missing
      ? 'missing folder'
      : (p.media_missing ? 'missing media' : (p.metadata_corrupted ? 'corrupted meta' : p.status));
    tdStatus.appendChild(st);
    tr.appendChild(tdStatus);

    const tdMod = document.createElement('td');
    tdMod.textContent = formatIsoDate(p.updated_at);
    tr.appendChild(tdMod);

    const tdAct = document.createElement('td');
    const actWrap = document.createElement('div');
    actWrap.className = 'row-actions';

    const openBtn = document.createElement('button');
    openBtn.type = 'button';
    openBtn.className = 'secondary small';
    openBtn.textContent = 'Open / Edit';
    openBtn.addEventListener('click', () => openProject(p.id, true, true));

    const renBtn = document.createElement('button');
    renBtn.type = 'button';
    renBtn.className = 'secondary small';
    renBtn.textContent = 'Rename';
    renBtn.addEventListener('click', () => openRenameDialog(p.id, p.name));

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'danger small';
    delBtn.textContent = 'Delete';
    delBtn.addEventListener('click', () => openDeleteDialog(p.id, p.name));

    actWrap.appendChild(openBtn);
    actWrap.appendChild(renBtn);
    actWrap.appendChild(delBtn);
    tdAct.appendChild(actWrap);
    tr.appendChild(tdAct);

    body.appendChild(tr);
  });
}

async function loadWaveform(projectId) {
  waveformPeaks = [];
  if (!projectId) return;
  try {
    const data = await apiClient.getJson(`/api/projects/${encodeURIComponent(projectId)}/waveform?buckets=260`);
    waveformPeaks = Array.isArray(data.peaks) ? data.peaks : [];
    if (data.duration) currentDurationSec = Number(data.duration);
    drawTimeline();
  } catch (_) {}
}

async function openProject(projectId, touch = true, updateHash = true) {
  await flushPendingSave();
  $('errorBox').classList.add('hidden');
  try {
    const proj = await apiClient.getJson(`/api/projects/${encodeURIComponent(projectId)}?touch=${touch ? 'true' : 'false'}`);

    currentProjectId = proj.id;
    currentProjectName = proj.name;
    currentProjectDetectedLanguage = proj.language || '';
    currentDurationSec = Number(proj.duration || 0);
    currentJob = proj.last_job_id || null;
    hasUnsavedChanges = false;
    latestSaveSeq = 0;
    undoStack = [];
    redoStack = [];
    selectedWordLoc = null;
    updateUndoButtons();
    $('wordInspector').classList.add('hidden');

    if (updateHash) history.replaceState(null, '', `#project=${proj.id}`);

    if (proj.status === 'processing' || proj.status === 'queued') {
      setActiveNav('new');
      $('progressPanel').classList.remove('hidden');
      if (currentJob) {
        if (pollHandle) clearInterval(pollHandle);
        pollHandle = setInterval(checkJob, 900);
        checkJob();
      }
      return;
    }

    $('progressPanel').classList.add('hidden');
    segments = Array.isArray(proj.segments) ? proj.segments : [];
    ensureCueWords();
    const orig = proj.original_transcript || {};

    if (proj.requested_language && $('language').querySelector(`option[value="${proj.requested_language}"]`)) {
      $('language').value = proj.requested_language;
    } else if (proj.language && $('language').querySelector(`option[value="${proj.language}"]`)) {
      $('language').value = proj.language;
    }

    const s = proj.settings || {};
    if (s.audio_enhancement && $('audioEnhancement').querySelector(`option[value="${s.audio_enhancement}"]`)) {
      $('audioEnhancement').value = s.audio_enhancement;
    }
    if (typeof s.enable_punctuation === 'boolean') $('enablePunctuation').checked = s.enable_punctuation;
    if (typeof s.enable_forced_alignment === 'boolean') $('enableForcedAlignment').checked = s.enable_forced_alignment;

    const cand = proj.source_candidate || orig.source_candidate || 'merged';
    if ($('liveCandidate').querySelector(`option[value="${cand}"]`)) $('liveCandidate').value = cand;
    const sm = proj.script_mode || orig.script_mode || 'marathi_native';
    const mappedSm = sm === 'roman_hinglish' ? 'hinglish' : sm;
    if ($('liveScriptMode').querySelector(`option[value="${mappedSm}"]`)) $('liveScriptMode').value = mappedSm;
    $('liveMaxWords').value = String(proj.max_words_per_line || orig.max_words_per_line || 4);

    const langLabel = (proj.language || proj.requested_language || 'unknown').toUpperCase();
    $('resultMeta').textContent = `${proj.original_filename} · ${langLabel} · ${formatDuration(proj.duration)} · ${segments.length} cues`;

    const warnBanner = $('projectWarningBanner');
    if (proj.warnings && proj.warnings.length) {
      warnBanner.textContent = proj.warnings.join(' ');
      warnBanner.classList.remove('hidden');
    } else {
      warnBanner.classList.add('hidden');
    }

    renderSegments();
    renderComparison({
      ...orig,
      script_text: proj.final_transcript_text || orig.script_text,
    });
    renderDiagnostics(orig);

    if (!proj.media_missing && !proj.folder_missing) {
      setupMediaPlayer({ id: proj.id, is_video: proj.is_video, mediaUrl: `/api/projects/${proj.id}/media` });
      loadWaveform(proj.id);
    } else {
      releaseMediaHandles();
    }

    setSaveState('saved', 'Saved');
    setActiveNav('editor');
  } catch (err) {
    showError(err.message, false);
    await navigateTo('projects', true);
  }
}

function ensureCueWords() {
  segments.forEach((seg) => {
    if (!Array.isArray(seg.words) || !seg.words.length) {
      const toks = String(seg.text || '').trim().split(/\s+/).filter(Boolean);
      const s = Number(seg.start) || 0;
      const e = Math.max(s + 0.05, Number(seg.end) || (s + 0.5));
      seg.words = toks.map((t) => ({
        start: s,
        end: e,
        text: t,
        source: 'segment_unaligned',
        is_estimated: true,
      }));
    }
  });
}

function openRenameDialog(projectId, currentName) {
  pendingRenameId = projectId;
  $('renameInput').value = currentName || '';
  $('renameModal').classList.remove('hidden');
  $('renameInput').focus();
}

$('renameCancelBtn').addEventListener('click', () => {
  pendingRenameId = null;
  $('renameModal').classList.add('hidden');
});

$('renameConfirmBtn').addEventListener('click', async () => {
  const newName = $('renameInput').value.trim();
  if (!pendingRenameId || !newName) return;
  try {
    const data = await apiClient.patchJson(`/api/projects/${encodeURIComponent(pendingRenameId)}`, { name: newName });
    if (currentProjectId === pendingRenameId) {
      currentProjectName = data.name;
      $('editorProjectTitle').textContent = data.name;
      if (!$('editorPanel').classList.contains('hidden')) $('topTitle').textContent = data.name;
    }
    pendingRenameId = null;
    $('renameModal').classList.add('hidden');
    await loadProjects($('projectSearch').value);
  } catch (err) {
    showError(err.message, false);
  }
});

function openDeleteDialog(projectId, projectName) {
  pendingDeleteId = projectId;
  $('deleteProjectLabel').textContent = `Project: ${projectName}`;
  $('deleteModal').classList.remove('hidden');
}

$('deleteCancelBtn').addEventListener('click', () => {
  pendingDeleteId = null;
  $('deleteModal').classList.add('hidden');
});

$('deleteConfirmBtn').addEventListener('click', async () => {
  if (!pendingDeleteId) return;
  const targetId = pendingDeleteId;
  pendingDeleteId = null;
  $('deleteModal').classList.add('hidden');

  if (currentProjectId === targetId) {
    if (saveDebounceTimer) { clearTimeout(saveDebounceTimer); saveDebounceTimer = null; }
    hasUnsavedChanges = false;
    releaseMediaHandles();
  }

  try {
    await apiClient.deleteJson(`/api/projects/${encodeURIComponent(targetId)}`);
    if (currentProjectId === targetId) {
      currentProjectId = null;
      currentProjectName = '';
      currentProjectDetectedLanguage = '';
      currentJob = null;
      segments = [];
      history.replaceState(null, '', '#projects');
    }
    await loadProjects($('projectSearch').value);
  } catch (err) {
    showError(err.message, false);
  }
});

function updateEngineNotice() {
  const eng = $('engine').value;
  $('engineNotice').textContent = ENGINE_NOTES[eng] || '';
  if (eng === 'auto_route') {
    $('engineHint').textContent = 'Language-Routed ASR · Acoustic Forced Alignment · Syntactic Cues';
  } else if (eng === 'compare') {
    $('engineHint').textContent = 'Dual-Model Comparison · Independent Raw Transcripts · Disagreement Flags';
  } else if (eng === 'indic_conformer') {
    $('engineHint').textContent = 'AI4Bharat IndicConformer ONNX · CTC Frames · Marathi / Hindi';
  } else if (eng === 'hinglish_apex') {
    $('engineHint').textContent = 'Oriserve Hinglish-Apex (CT2 Turbo) · Conversational Hinglish';
  } else if (eng === 'hinglish_ct2') {
    $('engineHint').textContent = 'Whisper-Hindi2Hinglish-Swift (CT2 Legacy)';
  } else {
    $('engineHint').textContent = `Whisper Large-v3 · ${$('computeType').value} · Beam ${$('beamSize').value}`;
  }
}
['engine', 'computeType', 'beamSize'].forEach(id => $(id).addEventListener('change', updateEngineNotice));

$('fileInput').addEventListener('change', e => setFile(e.target.files[0]));
function setFile(file) {
  if (!file) return;
  selectedFile = file;
  $('fileLabel').textContent = file.name;
  if (!$('projectName').value.trim()) {
    $('projectName').value = file.name.replace(/\.[^/.]+$/, '');
  }
  updateGenerateButtonState();
  $('errorBox').classList.add('hidden');
}

const dz = $('dropzone');
['dragenter', 'dragover'].forEach(evt => dz.addEventListener(evt, e => { e.preventDefault(); dz.classList.add('drag'); }));
['dragleave', 'drop'].forEach(evt => dz.addEventListener(evt, e => { e.preventDefault(); dz.classList.remove('drag'); }));
dz.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));

$('generateBtn').addEventListener('click', async () => {
  if (!selectedFile) return;
  if (apiClient.isHostedOrigin && !apiClient.connected) {
    showError('Connect to your local Windows computer (http://127.0.0.1:8000) before transcribing media.', false);
    return;
  }
  await flushPendingSave();
  $('generateBtn').disabled = true;
  $('errorBox').classList.add('hidden');
  $('editorPanel').classList.add('hidden');
  $('progressPanel').classList.remove('hidden');
  setProgress(2, 'Uploading file', 'Creating project folder and copying media…');

  const form = new FormData();
  form.append('file', selectedFile);
  form.append('project_name', $('projectName').value.trim());
  form.append('language', $('language').value);
  form.append('engine', $('engine').value);
  form.append('compare_models', $('engine').value === 'compare' ? 'true' : 'false');
  form.append('script_mode', $('scriptMode').value);
  form.append('audio_enhancement', $('audioEnhancement').value);
  form.append('max_words_per_line', $('maxWords').value);
  form.append('compute_type', $('computeType').value);
  form.append('beam_size', $('beamSize').value);
  form.append('vad_filter', $('vadFilter').checked ? 'true' : 'false');
  form.append('enable_punctuation', $('enablePunctuation').checked ? 'true' : 'false');
  form.append('enable_forced_alignment', $('enableForcedAlignment').checked ? 'true' : 'false');

  try {
    const data = await apiClient.postForm('/api/transcribe', form);
    currentJob = data.job_id;
    currentProjectId = data.project_id || null;
    currentProjectName = data.project_name || $('projectName').value.trim();
    if (currentProjectId) history.replaceState(null, '', `#project=${currentProjectId}`);
    if (pollHandle) clearInterval(pollHandle);
    pollHandle = setInterval(checkJob, 900);
    checkJob();
  } catch (err) {
    showError(err.message, true);
    updateGenerateButtonState();
  }
});

function setProgress(value, title, message) {
  $('progressBar').style.width = `${value}%`;
  $('progressPercent').textContent = `${value}%`;
  $('progressTitle').textContent = title;
  $('progressMessage').textContent = message;
}

async function checkJob() {
  if (!currentJob) return;
  try {
    const job = await apiClient.getJson(`/api/jobs/${encodeURIComponent(currentJob)}`);
    setProgress(job.progress || 0, job.status === 'completed' ? 'Transcription complete' : 'Transcribing', job.message || 'Processing…');
    if (job.status === 'completed') {
      clearInterval(pollHandle);
      updateGenerateButtonState();
      if (job.project_id) {
        await openProject(job.project_id, false, true);
      } else {
        segments = job.result.segments || [];
        ensureCueWords();
        renderSegments();
        renderComparison(job.result);
        renderDiagnostics(job.result);
        setupMediaPlayer({ id: job.id, is_video: job.is_video, mediaUrl: `/api/media/${job.id}` });
        setSaveState('saved', 'Saved');
        setActiveNav('editor');
      }
    } else if (job.status === 'error') {
      clearInterval(pollHandle);
      showError(job.message, true);
      updateGenerateButtonState();
    }
  } catch (err) {
    clearInterval(pollHandle);
    showError(err.message, true);
    updateGenerateButtonState();
  }
}

function renderComparison(result) {
  $('compareWhisperText').textContent = result.whisper_raw_text || 'Not run';
  if (result.hinglish_raw_text && !result.indic_raw_text) {
    $('compareSecondaryLabel').textContent = 'HINGLISH CANDIDATE RAW TRANSCRIPT (UNALTERED)';
    $('compareIndicText').textContent = result.hinglish_raw_text;
  } else {
    $('compareSecondaryLabel').textContent = 'AI4BHARAT RAW TRANSCRIPT (UNALTERED)';
    $('compareIndicText').textContent = result.indic_raw_text || 'Not run';
  }
  $('compareFinalText').textContent = result.script_text || result.raw_text || '(empty)';
  $('finalCompareLabel').textContent = result.punctuated_text ? 'FINAL OUTPUT (WORD-INVARIANT PUNCTUATION + SCRIPT)' : 'FINAL TRANSCRIPT';

  const comp = result.comparison || {};
  const disagreements = comp.disagreements || [];
  $('disagreeCount').textContent = String(disagreements.length);
  $('comparisonBox').open = disagreements.length > 0;

  const dList = $('disagreementList');
  dList.innerHTML = '';
  if (!disagreements.length) {
    dList.innerHTML = '<span style="font-size:10px;color:#7c7f8a">No disagreements flagged.</span>';
  } else {
    disagreements.forEach(d => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'disagree-pill';
      const pTxt = d.primary_text || d.indic_text || '—';
      const sTxt = d.secondary_text || d.whisper_text || '—';
      btn.textContent = `[${timecode(d.start).slice(3, 8)}] Primary: "${pTxt}" vs Secondary: "${sTxt}"`;
      btn.addEventListener('click', () => seekPlayer(d.start));
      dList.appendChild(btn);
    });
  }

  const tList = $('termChangeList');
  tList.innerHTML = '';
  const changes = comp.evidence_transfers || comp.terminology_changes || [];
  if (!changes.length) {
    tList.innerHTML = '<span style="font-size:10px;color:#7c7f8a">None</span>';
  } else {
    changes.forEach(c => {
      const span = document.createElement('span');
      span.className = 'term-pill';
      span.textContent = `${c.original} → ${c.selected || c.normalized} (${c.reason})`;
      tList.appendChild(span);
    });
  }
}

function getActiveMedia() {
  const vid = $('videoPlayer');
  const aud = $('audioPlayer');
  return !vid.classList.contains('hidden') ? vid : aud;
}

function setupMediaPlayer(mediaInfo) {
  const wrap = $('mediaPreviewWrap');
  const vid = $('videoPlayer');
  const aud = $('audioPlayer');
  vid.classList.add('hidden');
  aud.classList.add('hidden');
  const mediaUrl = apiClient.url(mediaInfo.mediaUrl || `/api/media/${mediaInfo.id}`);
  const activePlayer = mediaInfo.is_video ? vid : aud;
  if (apiClient.isHostedOrigin) {
    activePlayer.crossOrigin = 'anonymous';
  } else {
    activePlayer.removeAttribute('crossorigin');
  }
  activePlayer.src = mediaUrl;
  activePlayer.classList.remove('hidden');
  wrap.classList.remove('hidden');

  activePlayer.onloadedmetadata = () => {
    if (Number.isFinite(activePlayer.duration) && activePlayer.duration > 0) {
      currentDurationSec = activePlayer.duration;
      drawTimeline();
    }
  };

  activePlayer.ontimeupdate = () => {
    const t = activePlayer.currentTime;
    const idx = segments.findIndex(s => t >= s.start && t <= s.end);
    $('liveCaption').textContent = idx >= 0 ? segments[idx].text : '—';
    const rows = $('segmentsBody').querySelectorAll('tr');
    rows.forEach((tr, i) => tr.classList.toggle('active-cue', i === idx));

    document.querySelectorAll('.word-chip').forEach((chip) => {
      const ws = Number(chip.dataset.start);
      const we = Number(chip.dataset.end);
      chip.classList.toggle('active-word', t >= ws && t <= we);
    });
    drawTimeline();
  };
}

function seekPlayer(seconds, autoPlay = true) {
  const active = getActiveMedia();
  if (active && active.src) {
    active.currentTime = Math.max(0, Number(seconds) || 0);
    if (autoPlay) active.play().catch(() => {});
    drawTimeline();
  }
}

// ---------- Interactive Waveform & Cue Timeline ----------

function drawTimeline() {
  const canvas = $('timelineCanvas');
  if (!canvas || $('editorPanel').classList.contains('hidden')) return;
  const scrollWrap = $('timelineScroll');
  const zoom = Number($('timelineZoom').value) || 1;
  const baseWidth = Math.max(700, scrollWrap.clientWidth || 880);
  const width = Math.round(baseWidth * zoom);
  if (canvas.width !== width) canvas.width = width;
  const height = canvas.height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);

  const dur = Math.max(currentDurationSec || 0.1, segments.length ? segments[segments.length - 1].end : 1);

  // Draw waveform envelope
  if (waveformPeaks.length) {
    ctx.fillStyle = '#2d3240';
    const barW = width / waveformPeaks.length;
    waveformPeaks.forEach((pk, idx) => {
      const barH = Math.max(2, pk * (height * 0.56));
      const x = idx * barW;
      const y = (height - barH) / 2;
      ctx.fillRect(x, y, Math.max(1, barW - 1), barH);
    });
  }

  // Draw cue bands
  const activeMedia = getActiveMedia();
  const playT = activeMedia && activeMedia.src ? (activeMedia.currentTime || 0) : 0;
  segments.forEach((seg) => {
    const x1 = (Number(seg.start) / dur) * width;
    const x2 = Math.max(x1 + 3, (Number(seg.end) / dur) * width);
    const active = playT >= seg.start && playT <= seg.end;
    ctx.fillStyle = active ? 'rgba(112, 199, 154, 0.30)' : 'rgba(130, 150, 195, 0.17)';
    ctx.fillRect(x1, 4, x2 - x1, height - 8);
    ctx.strokeStyle = active ? '#70c79a' : '#4a5266';
    ctx.strokeRect(x1, 4, x2 - x1, height - 8);
  });

  // Draw playhead
  const px = Math.min(width - 1, Math.max(0, (playT / dur) * width));
  ctx.strokeStyle = '#f28b82';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, 0);
  ctx.lineTo(px, height);
  ctx.stroke();
  ctx.lineWidth = 1;
}

$('timelineZoom').addEventListener('change', drawTimeline);
$('timelineCanvas').addEventListener('click', (e) => {
  const rect = $('timelineCanvas').getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
  const dur = Math.max(currentDurationSec || 0.1, segments.length ? segments[segments.length - 1].end : 1);
  seekPlayer(ratio * dur, true);
});

// ---------- Timecode & Cue / Word Actions ----------

function timecode(sec) {
  const totalMs = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const h = Math.floor(totalMs / 3600000);
  const m = Math.floor((totalMs % 3600000) / 60000);
  const s = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(ms).padStart(3, '0')}`;
}

function parseTime(value) {
  const clean = String(value || '').trim().replace(',', '.');
  const parts = clean.split(':');
  if (parts.length !== 3) return 0;
  const val = Number(parts[0]) * 3600 + Number(parts[1]) * 60 + Number(parts[2]);
  return Number.isFinite(val) ? Math.max(0, val) : 0;
}

function syncCueTextFromWords(cue) {
  cue.text = (cue.words || []).map(w => w.text.trim()).filter(Boolean).join(' ').trim();
  if (cue.words && cue.words.length) {
    const validStarts = cue.words.map(w => Number(w.start)).filter(Number.isFinite);
    const validEnds = cue.words.map(w => Number(w.end)).filter(Number.isFinite);
    if (validStarts.length && validEnds.length) {
      cue.start = Math.min(...validStarts);
      cue.end = Math.max(cue.start + 0.05, Math.max(...validEnds));
    }
  }
}

function selectWord(cueIdx, wordIdx) {
  const cue = segments[cueIdx];
  const w = cue && cue.words && cue.words[wordIdx];
  if (!w) return;
  selectedWordLoc = { cueIdx, wordIdx };
  $('wordInspector').classList.remove('hidden');
  $('selectedWordInput').value = w.text;
  $('selectedWordTime').textContent = `${Number(w.start).toFixed(2)}s -> ${Number(w.end).toFixed(2)}s (${w.source || 'asr'})`;
  $('moveWordPrevBtn').disabled = cueIdx === 0 && wordIdx > 0 ? false : (cueIdx === 0 && wordIdx === 0);
  $('moveWordNextBtn').disabled = cueIdx >= segments.length - 1 && wordIdx >= cue.words.length - 1;
  renderSegments();
  seekPlayer(w.start, false);
}

$('playWordBtn').addEventListener('click', () => {
  if (!selectedWordLoc) return;
  const w = segments[selectedWordLoc.cueIdx]?.words?.[selectedWordLoc.wordIdx];
  if (w) seekPlayer(w.start, true);
});

$('selectedWordInput').addEventListener('change', () => {
  if (!selectedWordLoc) return;
  const cue = segments[selectedWordLoc.cueIdx];
  const w = cue?.words?.[selectedWordLoc.wordIdx];
  if (!w) return;
  const val = $('selectedWordInput').value.trim();
  if (!val || val === w.text) return;
  pushUndoSnapshot();
  const parts = val.split(/\s+/).filter(Boolean);
  if (parts.length === 1) {
    w.text = parts[0];
  } else {
    // User split/expanded a single word into multiple words: preserve original span explicitly without fake per-word timings
    const spanS = Number(w.start);
    const spanE = Number(w.end);
    const inserted = parts.map((p) => ({
      start: spanS,
      end: spanE,
      text: p,
      source: 'user_edited',
      is_estimated: true,
    }));
    cue.words.splice(selectedWordLoc.wordIdx, 1, ...inserted);
  }
  syncCueTextFromWords(cue);
  renderSegments();
  drawTimeline();
  scheduleAutoSave(400);
});

$('deleteWordBtn').addEventListener('click', () => {
  if (!selectedWordLoc) return;
  const { cueIdx, wordIdx } = selectedWordLoc;
  const cue = segments[cueIdx];
  if (!cue?.words?.[wordIdx]) return;
  pushUndoSnapshot();
  cue.words.splice(wordIdx, 1);
  if (!cue.words.length) {
    segments.splice(cueIdx, 1);
    selectedWordLoc = null;
    $('wordInspector').classList.add('hidden');
  } else {
    syncCueTextFromWords(cue);
    selectedWordLoc = { cueIdx, wordIdx: Math.min(wordIdx, cue.words.length - 1) };
  }
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
});

$('moveWordPrevBtn').addEventListener('click', () => {
  if (!selectedWordLoc) return;
  const { cueIdx, wordIdx } = selectedWordLoc;
  if (cueIdx <= 0 || !segments[cueIdx]?.words?.length) return;
  pushUndoSnapshot();
  const moving = segments[cueIdx].words.splice(wordIdx, 1)[0];
  segments[cueIdx - 1].words.push(moving);
  syncCueTextFromWords(segments[cueIdx - 1]);
  if (!segments[cueIdx].words.length) {
    segments.splice(cueIdx, 1);
  } else {
    syncCueTextFromWords(segments[cueIdx]);
  }
  selectedWordLoc = { cueIdx: cueIdx - 1, wordIdx: segments[cueIdx - 1].words.length - 1 };
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
});

$('moveWordNextBtn').addEventListener('click', () => {
  if (!selectedWordLoc) return;
  const { cueIdx, wordIdx } = selectedWordLoc;
  if (cueIdx >= segments.length - 1 || !segments[cueIdx]?.words?.length) return;
  pushUndoSnapshot();
  const moving = segments[cueIdx].words.splice(wordIdx, 1)[0];
  segments[cueIdx + 1].words.unshift(moving);
  syncCueTextFromWords(segments[cueIdx + 1]);
  let targetCueIdx = cueIdx + 1;
  if (!segments[cueIdx].words.length) {
    segments.splice(cueIdx, 1);
    targetCueIdx = cueIdx;
  } else {
    syncCueTextFromWords(segments[cueIdx]);
  }
  selectedWordLoc = { cueIdx: targetCueIdx, wordIdx: 0 };
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
});

$('splitCueBtn').addEventListener('click', () => {
  if (!segments.length) return;
  const active = getActiveMedia();
  const playT = active && active.src ? (active.currentTime || 0) : 0;

  let cueIdx = selectedWordLoc ? selectedWordLoc.cueIdx : segments.findIndex(s => playT >= s.start && playT <= s.end);
  if (cueIdx < 0) cueIdx = 0;
  const cue = segments[cueIdx];
  ensureCueWords();
  if (!cue || cue.words.length < 2) return;

  let splitAt = selectedWordLoc && selectedWordLoc.cueIdx === cueIdx && selectedWordLoc.wordIdx > 0
    ? selectedWordLoc.wordIdx
    : cue.words.findIndex(w => w.start >= playT);
  if (splitAt <= 0 || splitAt >= cue.words.length) {
    splitAt = Math.max(1, Math.floor(cue.words.length / 2));
  }

  pushUndoSnapshot();
  const leftWords = cue.words.slice(0, splitAt);
  const rightWords = cue.words.slice(splitAt);
  const leftCue = { start: leftWords[0].start, end: Math.max(leftWords[0].start + 0.05, leftWords[leftWords.length - 1].end), words: leftWords, text: '' };
  const rightCue = { start: rightWords[0].start, end: Math.max(rightWords[0].start + 0.05, rightWords[rightWords.length - 1].end), words: rightWords, text: '' };
  syncCueTextFromWords(leftCue);
  syncCueTextFromWords(rightCue);
  segments.splice(cueIdx, 1, leftCue, rightCue);
  selectedWordLoc = null;
  $('wordInspector').classList.add('hidden');
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
});

$('addCueBtn').addEventListener('click', () => {
  pushUndoSnapshot();
  const active = getActiveMedia();
  const lastEnd = segments.length ? Number(segments[segments.length - 1].end) : 0;
  const s = (active && active.src && active.currentTime > 0) ? round3(active.currentTime) : round3(lastEnd + 0.1);
  const e = round3(s + 1.5);
  segments.push({
    start: s,
    end: e,
    text: 'New subtitle',
    words: [
      { start: s, end: e, text: 'New', source: 'user_edited', is_estimated: true },
      { start: s, end: e, text: 'subtitle', source: 'user_edited', is_estimated: true },
    ],
  });
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
});

function round3(v) {
  return Math.round((Number(v) || 0) * 1000) / 1000;
}

function mergeWithNextCue(idx) {
  if (idx < 0 || idx >= segments.length - 1) return;
  pushUndoSnapshot();
  ensureCueWords();
  const combinedWords = [...segments[idx].words, ...segments[idx + 1].words];
  const mergedCue = { start: segments[idx].start, end: segments[idx + 1].end, words: combinedWords, text: '' };
  syncCueTextFromWords(mergedCue);
  segments.splice(idx, 2, mergedCue);
  selectedWordLoc = null;
  $('wordInspector').classList.add('hidden');
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
}

function deleteCueAt(idx) {
  if (idx < 0 || idx >= segments.length) return;
  pushUndoSnapshot();
  segments.splice(idx, 1);
  selectedWordLoc = null;
  $('wordInspector').classList.add('hidden');
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
}

function moveCue(idx, delta) {
  const targetIdx = idx + delta;
  if (targetIdx < 0 || targetIdx >= segments.length) return;
  pushUndoSnapshot();
  const tmp = segments[idx];
  segments[idx] = segments[targetIdx];
  segments[targetIdx] = tmp;
  selectedWordLoc = null;
  renderSegments();
  drawTimeline();
  scheduleAutoSave(250);
}

function doUndo() {
  if (!undoStack.length) return;
  redoStack.push({ segments: cloneSegments(segments), selectedWordLoc: selectedWordLoc ? { ...selectedWordLoc } : null });
  const prev = undoStack.pop();
  segments = prev.segments;
  selectedWordLoc = prev.selectedWordLoc;
  updateUndoButtons();
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
}

function doRedo() {
  if (!redoStack.length) return;
  undoStack.push({ segments: cloneSegments(segments), selectedWordLoc: selectedWordLoc ? { ...selectedWordLoc } : null });
  const nxt = redoStack.pop();
  segments = nxt.segments;
  selectedWordLoc = nxt.selectedWordLoc;
  updateUndoButtons();
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
}

$('undoBtn').addEventListener('click', doUndo);
$('redoBtn').addEventListener('click', doRedo);
document.addEventListener('keydown', (e) => {
  if ($('editorPanel').classList.contains('hidden')) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
    if (document.activeElement?.tagName !== 'INPUT') {
      e.preventDefault();
      doUndo();
    }
  } else if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))) {
    if (document.activeElement?.tagName !== 'INPUT') {
      e.preventDefault();
      doRedo();
    }
  }
});

// ---------- Find & Replace ----------

function refreshFindMatches() {
  findQuery = $('findInput').value.trim();
  findMatches = [];
  if (findQuery) {
    const qLower = findQuery.toLowerCase();
    segments.forEach((seg, ci) => {
      if (String(seg.text || '').toLowerCase().includes(qLower)) {
        findMatches.push(ci);
      }
    });
  }
  $('findCount').textContent = findQuery ? `${findMatches.length} cue match(es)` : '';
}

$('findInput').addEventListener('input', () => {
  findCursor = -1;
  refreshFindMatches();
  renderSegments();
});

$('findNextBtn').addEventListener('click', () => {
  refreshFindMatches();
  if (!findMatches.length) return;
  findCursor = (findCursor + 1) % findMatches.length;
  const targetCueIdx = findMatches[findCursor];
  const row = $('segmentsBody').querySelectorAll('tr')[targetCueIdx];
  if (row) row.scrollIntoView({ block: 'center', behavior: 'smooth' });
  seekPlayer(segments[targetCueIdx].start, false);
});

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function replaceTextPreservingTimings(seg, q, rep, onlyFirst) {
  const re = new RegExp(escapeRegExp(q), onlyFirst ? 'i' : 'gi');
  let replaced = false;
  if (Array.isArray(seg.words) && seg.words.length) {
    for (let i = 0; i < seg.words.length; i += 1) {
      const wt = String(seg.words[i].text || '');
      if (re.test(wt)) {
        re.lastIndex = 0;
        const newWt = wt.replace(re, rep).trim();
        seg.words[i].text = newWt || wt;
        seg.words[i].source = 'user_edited';
        replaced = true;
        if (onlyFirst) break;
      }
    }
  }
  if (!replaced) {
    seg.text = String(seg.text || '').replace(re, rep);
  } else {
    seg.text = seg.words.map(w => w.text.trim()).filter(Boolean).join(' ').trim();
  }
}

$('replaceOneBtn').addEventListener('click', () => {
  const q = $('findInput').value;
  const rep = $('replaceInput').value;
  if (!q) return;
  refreshFindMatches();
  if (!findMatches.length) return;
  const idx = findCursor >= 0 && findCursor < findMatches.length ? findMatches[findCursor] : findMatches[0];
  pushUndoSnapshot();
  replaceTextPreservingTimings(segments[idx], q, rep, true);
  refreshFindMatches();
  renderSegments();
  scheduleAutoSave(350);
});

$('replaceAllBtn').addEventListener('click', () => {
  const q = $('findInput').value;
  const rep = $('replaceInput').value;
  if (!q) return;
  refreshFindMatches();
  if (!findMatches.length) return;
  pushUndoSnapshot();
  findMatches.forEach((ci) => replaceTextPreservingTimings(segments[ci], q, rep, false));
  refreshFindMatches();
  renderSegments();
  scheduleAutoSave(350);
});

// ---------- Render Table & Word Chips ----------

function renderSegments() {
  const body = $('segmentsBody');
  body.innerHTML = '';
  const qLower = (findQuery || '').toLowerCase();

  segments.forEach((seg, i) => {
    const tr = document.createElement('tr');
    const num = document.createElement('td');
    num.className = 'num';
    const numTxt = document.createElement('span');
    numTxt.textContent = String(i + 1);
    numTxt.title = 'Seek preview to this cue';
    numTxt.addEventListener('click', () => seekPlayer(seg.start));
    num.appendChild(numTxt);

    const ord = document.createElement('span');
    ord.className = 'order-btns';
    const up = document.createElement('button');
    up.type = 'button';
    up.className = 'order-btn';
    up.textContent = '↑';
    up.title = 'Move subtitle up';
    up.disabled = i === 0;
    up.addEventListener('click', (e) => { e.stopPropagation(); moveCue(i, -1); });

    const dn = document.createElement('button');
    dn.type = 'button';
    dn.className = 'order-btn';
    dn.textContent = '↓';
    dn.title = 'Move subtitle down';
    dn.disabled = i === segments.length - 1;
    dn.addEventListener('click', (e) => { e.stopPropagation(); moveCue(i, 1); });

    ord.appendChild(up);
    ord.appendChild(dn);
    num.appendChild(ord);
    tr.appendChild(num);

    [['start', 'time'], ['end', 'time']].forEach(([key, cls]) => {
      const td = document.createElement('td');
      const input = document.createElement('input');
      input.className = cls;
      input.value = timecode(seg[key]);
      input.setAttribute('aria-label', `${key} for subtitle ${i + 1}`);
      input.addEventListener('focus', () => { input.dataset.before = input.value; });
      input.addEventListener('input', () => {
        seg[key] = parseTime(input.value);
        drawTimeline();
        scheduleAutoSave(500);
      });
      input.addEventListener('blur', () => {
        if (input.dataset.before !== input.value) {
          pushUndoSnapshot();
        }
        seg[key] = parseTime(input.value);
        drawTimeline();
        if (hasUnsavedChanges) flushPendingSave();
      });
      td.appendChild(input);
      tr.appendChild(td);
    });

    // Cue text input + interactive word chips
    const tdTxt = document.createElement('td');
    const txtInput = document.createElement('input');
    txtInput.className = 'text';
    txtInput.value = seg.text;
    txtInput.setAttribute('aria-label', `text for subtitle ${i + 1}`);
    txtInput.addEventListener('focus', () => { txtInput.dataset.before = txtInput.value; });
    txtInput.addEventListener('input', () => {
      seg.text = txtInput.value;
      scheduleAutoSave(650);
    });
    txtInput.addEventListener('blur', () => {
      const nextText = txtInput.value;
      if (txtInput.dataset.before !== undefined && txtInput.dataset.before !== nextText) {
        pushUndoSnapshot();
        const toks = nextText.trim().split(/\s+/).filter(Boolean);
        if (Array.isArray(seg.words) && seg.words.length === toks.length) {
          toks.forEach((tk, wi) => { seg.words[wi].text = tk; });
        } else {
          // Different word count after freeform cue edit: preserve cue bounds explicitly without inventing fake sub-word splits
          seg.words = toks.map((tk) => ({
            start: Number(seg.start) || 0,
            end: Number(seg.end) || 0,
            text: tk,
            source: 'user_edited',
            is_estimated: true,
          }));
        }
        renderSegments();
      }
      if (hasUnsavedChanges) flushPendingSave();
    });
    tdTxt.appendChild(txtInput);

    if (Array.isArray(seg.words) && seg.words.length) {
      const chipsWrap = document.createElement('div');
      chipsWrap.className = 'word-chips';
      seg.words.forEach((w, wi) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'word-chip';
        btn.dataset.start = String(w.start);
        btn.dataset.end = String(w.end);
        if (w.is_estimated) btn.classList.add('estimated');
        if (selectedWordLoc && selectedWordLoc.cueIdx === i && selectedWordLoc.wordIdx === wi) {
          btn.classList.add('selected');
        }
        if (qLower && String(w.text || '').toLowerCase().includes(qLower)) {
          btn.classList.add('match-hit');
        }
        btn.textContent = w.text;
        btn.title = `${Number(w.start).toFixed(2)}s - ${Number(w.end).toFixed(2)}s (${w.source || 'asr'})`;
        btn.addEventListener('click', () => selectWord(i, wi));
        chipsWrap.appendChild(btn);
      });
      tdTxt.appendChild(chipsWrap);
    }
    tr.appendChild(tdTxt);

    // Cue actions (Merge / Delete)
    const tdAct = document.createElement('td');
    tdAct.className = 'cue-actions-cell';
    const wrap = document.createElement('div');
    wrap.className = 'row-actions';
    const mergeBtn = document.createElement('button');
    mergeBtn.type = 'button';
    mergeBtn.className = 'secondary small';
    mergeBtn.textContent = 'Merge ↓';
    mergeBtn.disabled = i >= segments.length - 1;
    mergeBtn.addEventListener('click', () => mergeWithNextCue(i));

    const delCueBtn = document.createElement('button');
    delCueBtn.type = 'button';
    delCueBtn.className = 'danger small';
    delCueBtn.textContent = '×';
    delCueBtn.title = 'Delete cue';
    delCueBtn.addEventListener('click', () => deleteCueAt(i));

    wrap.appendChild(mergeBtn);
    wrap.appendChild(delCueBtn);
    tdAct.appendChild(wrap);
    tr.appendChild(tdAct);

    body.appendChild(tr);
  });
  $('segmentCount').textContent = `${segments.length} subtitle cues`;
}

function renderDiagnostics(result) {
  const d = result.diagnostics || {};
  const q = d.audio_quality || result.audio_quality || {};
  const gpuAfter = d.gpu_after && d.gpu_after.available
    ? `${d.gpu_after.memory_used_mb} / ${d.gpu_after.memory_total_mb} MB`
    : 'N/A';

  const items = [
    ['ENGINE / MODEL', `${d.engine || '-'} (${d.model_name || '-'})`],
    ['DEVICE / PROVIDER', `${(d.device || '-').toUpperCase()} · ${d.provider || d.compute_type || '-'}`],
    ['AUDIO QUALITY', q.estimated_snr_db !== undefined ? `SNR ${q.estimated_snr_db}dB · ${q.rms_dbfs}dBFS (${d.audio_enhancement_applied || 'none'})` : `${d.audio_duration_sec ?? 0}s`],
    ['EXTRACT / ENHANCE', `${d.audio_extract_sec ?? 0}s (${d.audio_cache_hit ? 'hit' : 'miss'}) + ${d.audio_enhance_sec ?? 0}s`],
    ['MODEL LOAD', `${d.model_load_sec ?? 0}s`],
    ['TRANSCRIBE TIME', `${d.transcribe_sec ?? 0}s (RTF ${d.realtime_factor ?? '-'})`],
    ['ALIGN / PUNCT / SEG', `${d.alignment_sec ?? 0}s / ${d.punctuation_sec ?? 0}s / ${d.segmentation_sec ?? 0}s`],
    ['SEGMENTER / COVERAGE', `${d.segmentation_method || '-'} · ${Math.round((d.audio_coverage_ratio || 0) * 100)}%`],
    ['GPU MEMORY', gpuAfter],
    ['WORDS -> CUES', `${d.word_count ?? 0} -> ${d.cue_count ?? 0}`],
  ];

  $('diagGrid').innerHTML = items.map(([k, v]) => `<div class="diag-item"><small>${k}</small><strong>${v}</strong></div>`).join('');
  const notes = (d.alignment_limitations || []).join(' ');
  $('alignmentNotes').textContent = notes ? `Alignment: ${d.alignment_method}. ${notes}` : '';
}

['language', 'audioEnhancement', 'enablePunctuation', 'enableForcedAlignment', 'liveScriptMode', 'liveMaxWords', 'liveCandidate'].forEach(id => {
  $(id).addEventListener('change', () => {
    if (currentProjectId && !$('editorPanel').classList.contains('hidden')) {
      scheduleAutoSave(300);
    }
  });
});

$('resegmentBtn').addEventListener('click', async () => {
  if (!currentProjectId && !currentJob) return;
  setSaveState('saving', 'Saving...');
  try {
    const endpoint = currentProjectId
      ? `/api/projects/${encodeURIComponent(currentProjectId)}/resegment`
      : `/api/jobs/${encodeURIComponent(currentJob)}/resegment`;
    const data = await apiClient.postJson(endpoint, {
      source_candidate: $('liveCandidate').value,
      max_words_per_line: Number($('liveMaxWords').value),
      script_mode: $('liveScriptMode').value,
      enable_punctuation: $('enablePunctuation').checked,
    });
    pushUndoSnapshot();
    segments = data.segments || [];
    ensureCueWords();
    $('compareFinalText').textContent = data.script_text || '';
    if (data.comparison) {
      renderComparison({ ...data, script_text: data.script_text });
    }
    renderSegments();
    drawTimeline();
    hasUnsavedChanges = false;
    setSaveState('saved', 'Saved');
    $('resultMeta').textContent = `Updated: ${segments.length} cues (${$('liveCandidate').value}, ${$('liveScriptMode').value}, ${$('liveMaxWords').value}w max)`;
  } catch (err) {
    setSaveState('error', 'Save failed');
    showError(err.message, false);
  }
});

$('exportBtn').addEventListener('click', async () => {
  if (!currentProjectId && !currentJob) return;
  await flushPendingSave();
  const format = $('exportFormat').value;
  try {
    const endpoint = currentProjectId
      ? `/api/projects/${encodeURIComponent(currentProjectId)}/export`
      : `/api/jobs/${encodeURIComponent(currentJob)}/export`;
    const data = await apiClient.postJson(endpoint, { segments, format });
    await apiClient.downloadFile(data.download_url, `${currentProjectName || 'subtitles'}.${format}`);
  } catch (err) {
    showError(err.message, false);
  }
});

function showError(message, showProgress = false) {
  $('errorBox').textContent = message;
  $('errorBox').classList.remove('hidden');
  if (showProgress) $('progressPanel').classList.remove('hidden');
}

[$('connectLocalBtn'), $('bannerConnectBtn')].forEach((btn) => {
  if (btn) btn.addEventListener('click', () => connectToLocalBackend({ userInitiated: true }));
});

initConfig();
routeFromHash();
