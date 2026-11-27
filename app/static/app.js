const $ = (id) => document.getElementById(id);
let selectedFile = null;
let currentJob = null;
let currentProjectId = null;
let currentProjectName = '';
let currentProjectDetectedLanguage = '';
let segments = [];
let pollHandle = null;
let terminologyEntries = [];

let saveDebounceTimer = null;
let hasUnsavedChanges = false;
let isSaving = false;
let latestSaveSeq = 0;
let pendingRenameId = null;
let pendingDeleteId = null;
let allProjectsCache = [];

const ENGINE_NOTES = {
  compare: "Marathi pairs AI4Bharat + Whisper Large-v3; Hindi & Hinglish pair Whisper Large-v3 (HI) + Hinglish-Swift-CT2, preserving both raw transcripts, flagging disagreements, and keeping English terms in Roman script.",
  whisper: "Whisper Large-v3 preserves Roman English in Marathi/Hindi sentences and outputs punctuation. Uses language-aware prompts & tail recovery on GPU.",
  indic_conformer: "AI4Bharat IndicConformer (ONNX) delivers high Marathi/Hindi Devanagari accuracy & fast CTC frame timings. Enable Roman English preservation to normalize technical terms.",
  hinglish_ct2: "Whisper-Hindi2Hinglish-Swift (CT2) is a fast Apache-2.0 Roman Hinglish model tuned for Hindi-English speech (not recommended for Marathi).",
};

async function initConfig() {
  try {
    const res = await fetch('/api/config');
    if (res.ok) {
      const data = await res.json();
      const s = data.settings || {};
      if (s.engine) $('engine').value = s.engine;
      if (s.script_mode) $('scriptMode').value = s.script_mode;
      if (s.max_words_per_line) $('maxWords').value = String(s.max_words_per_line);
      if (s.compute_type) $('computeType').value = s.compute_type;
      if (s.beam_size) $('beamSize').value = String(s.beam_size);
      if (typeof s.vad_filter === 'boolean') $('vadFilter').checked = s.vad_filter;
      if (typeof s.use_correction === 'boolean') $('useCorrection').checked = s.use_correction;
      if (typeof s.preserve_terminology === 'boolean') $('preserveTerminology').checked = s.preserve_terminology;
      if (s.custom_vocab) $('customVocab').value = s.custom_vocab;

      if (data.gpu && data.gpu.available) {
        $('gpuStatusPill').textContent = `${data.gpu.name} · ${data.gpu.memory_free_mb}MB free`;
        $('deviceBadge').textContent = 'CUDA GPU';
      } else {
        $('gpuStatusPill').textContent = 'CPU / No CUDA GPU';
      }
      updateEngineNotice();
    }
  } catch (_) {}
  loadTerminology();
  routeFromHash();
}

function setSaveState(state, label) {
  const badge = $('saveStatus');
  if (!badge) return;
  badge.classList.remove('saved', 'saving', 'error');
  badge.classList.add(state);
  badge.textContent = label;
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
      preserve_terminology: $('preserveTerminology').checked,
      use_correction: $('useCorrection').checked,
      custom_vocab: $('customVocab').value,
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
    const res = await fetch(`/api/projects/${targetId}/save`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildSavePayload()),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || 'Save failed');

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
  const url = `/api/projects/${currentProjectId}/save`;
  const payload = JSON.stringify(buildSavePayload());
  try {
    if (navigator.sendBeacon) {
      const ok = navigator.sendBeacon(url, new Blob([payload], { type: 'application/json' }));
      if (ok) return;
    }
    fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: payload, keepalive: true });
  } catch (_) {}
}

window.addEventListener('pagehide', beaconSaveOnExit);
window.addEventListener('beforeunload', beaconSaveOnExit);
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') beaconSaveOnExit();
});

function releaseMediaHandles() {
  const vid = $('videoPlayer');
  const aud = $('audioPlayer');
  [vid, aud].forEach(el => {
    if (!el) return;
    try { el.pause(); } catch (_) {}
    el.removeAttribute('src');
    try { el.load(); } catch (_) {}
    el.classList.add('hidden');
  });
  $('mediaPreviewWrap').classList.add('hidden');
}

function setActiveNav(mode) {
  ['navNew', 'navProjects', 'navEditor'].forEach(id => $(id).classList.remove('active'));
  $('setupSection').classList.add('hidden');
  $('projectsView').classList.add('hidden');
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
    $('topSubhead').textContent = 'Edit cues and timestamps directly — changes auto-save to project storage.';
  } else {
    $('navNew').classList.add('active');
    $('setupSection').classList.remove('hidden');
    $('topEyebrow').textContent = 'LOCAL TRANSCRIPTION WORKSPACE';
    $('topTitle').textContent = 'Generate subtitles';
    $('topSubhead').textContent = 'Marathi, Hindi, English, and Hinglish subtitles with mixed-script terminology & model comparison.';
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
  } else {
    if (updateHash) history.replaceState(null, '', '#workspace');
    setActiveNav('new');
  }
}

async function routeFromHash() {
  const h = window.location.hash || '';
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
  try {
    const qs = query.trim() ? `?q=${encodeURIComponent(query.trim())}` : '';
    const res = await fetch(`/api/projects${qs}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Could not load projects');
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

async function openProject(projectId, touch = true, updateHash = true) {
  await flushPendingSave();
  $('errorBox').classList.add('hidden');
  try {
    const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}?touch=${touch ? 'true' : 'false'}`);
    const proj = await res.json();
    if (!res.ok) throw new Error(proj.detail || 'Could not open project');

    currentProjectId = proj.id;
    currentProjectName = proj.name;
    currentProjectDetectedLanguage = proj.language || '';
    currentJob = proj.last_job_id || null;
    hasUnsavedChanges = false;
    latestSaveSeq = 0;

    if (updateHash) history.replaceState(null, '', `#project=${proj.id}`);

    // If still transcribing, switch to workspace progress view and resume polling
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
    const orig = proj.original_transcript || {};

    if (proj.requested_language && $('language').querySelector(`option[value="${proj.requested_language}"]`)) {
      $('language').value = proj.requested_language;
    } else if (proj.language && $('language').querySelector(`option[value="${proj.language}"]`)) {
      $('language').value = proj.language;
    }

    const s = proj.settings || {};
    if (typeof s.preserve_terminology === 'boolean') $('preserveTerminology').checked = s.preserve_terminology;
    if (typeof s.use_correction === 'boolean') $('useCorrection').checked = s.use_correction;
    if (typeof s.custom_vocab === 'string') $('customVocab').value = s.custom_vocab;

    $('liveCandidate').value = proj.source_candidate || orig.source_candidate || 'merged';
    $('liveScriptMode').value = proj.script_mode || orig.script_mode || 'marathi_native';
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
      use_correction: Boolean(s.use_correction),
      mixed_script_normalized: orig.mixed_script_normalized,
    });
    renderDiagnostics(orig);

    if (!proj.media_missing && !proj.folder_missing) {
      setupMediaPlayer({ id: proj.id, is_video: proj.is_video, mediaUrl: `/api/projects/${proj.id}/media` });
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
    const res = await fetch(`/api/projects/${encodeURIComponent(pendingRenameId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: newName }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Rename failed');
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
    const res = await fetch(`/api/projects/${encodeURIComponent(targetId)}`, { method: 'DELETE' });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const extra = data.remaining_files && data.remaining_files.length
        ? ` Remaining files: ${data.remaining_files.join(', ')}`
        : '';
      throw new Error((data.detail || 'Delete failed') + extra);
    }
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

async function loadTerminology() {
  try {
    const res = await fetch('/api/terminology');
    if (!res.ok) return;
    const data = await res.json();
    terminologyEntries = data.entries || [];
    renderTerminology();
  } catch (_) {}
}

function renderTerminology() {
  $('dictCount').textContent = String(terminologyEntries.length);
  const list = $('dictList');
  list.innerHTML = '';
  terminologyEntries.forEach((entry, idx) => {
    const chip = document.createElement('span');
    chip.className = 'dict-chip';
    const labelSpan = document.createElement('span');
    const b = document.createElement('b');
    b.textContent = entry.roman;
    labelSpan.appendChild(b);
    labelSpan.appendChild(document.createTextNode(` (${(entry.variants || []).slice(0, 2).join(', ')})`));
    chip.appendChild(labelSpan);

    const del = document.createElement('button');
    del.type = 'button';
    del.textContent = '×';
    del.title = 'Remove term';
    del.addEventListener('click', async () => {
      terminologyEntries.splice(idx, 1);
      await saveTerminology();
    });
    chip.appendChild(del);
    list.appendChild(chip);
  });
}

async function saveTerminology() {
  const res = await fetch('/api/terminology', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ entries: terminologyEntries }),
  });
  if (res.ok) {
    const data = await res.json();
    terminologyEntries = data.entries || terminologyEntries;
    renderTerminology();
  }
}

$('toggleDictBtn').addEventListener('click', () => {
  $('dictEditorBody').classList.toggle('hidden');
});

$('addDictBtn').addEventListener('click', async () => {
  const roman = $('dictRomanInput').value.trim();
  const variants = $('dictVariantsInput').value.split(',').map(v => v.trim()).filter(Boolean);
  if (!roman) return;
  const existing = terminologyEntries.find(e => e.roman.toLowerCase() === roman.toLowerCase());
  if (existing) {
    existing.variants = Array.from(new Set([...(existing.variants || []), ...variants]));
  } else {
    terminologyEntries.unshift({ roman, variants });
  }
  $('dictRomanInput').value = '';
  $('dictVariantsInput').value = '';
  await saveTerminology();
});

function updateEngineNotice() {
  const eng = $('engine').value;
  $('engineNotice').textContent = ENGINE_NOTES[eng] || '';
  if (eng === 'compare') {
    $('engineHint').textContent = 'AI4Bharat + Whisper Comparison · Mixed-Script Terminology · Local Processing';
  } else if (eng === 'indic_conformer') {
    $('engineHint').textContent = 'AI4Bharat IndicConformer ONNX · CTC timestamps · Marathi / Hindi';
  } else if (eng === 'hinglish_ct2') {
    $('engineHint').textContent = 'Whisper-Hindi2Hinglish-Swift (CT2) · Roman Hinglish · Hindi / English';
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
  $('generateBtn').disabled = false;
  $('errorBox').classList.add('hidden');
}

const dz = $('dropzone');
['dragenter', 'dragover'].forEach(evt => dz.addEventListener(evt, e => { e.preventDefault(); dz.classList.add('drag'); }));
['dragleave', 'drop'].forEach(evt => dz.addEventListener(evt, e => { e.preventDefault(); dz.classList.remove('drag'); }));
dz.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));

$('generateBtn').addEventListener('click', async () => {
  if (!selectedFile) return;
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
  form.append('preserve_terminology', $('preserveTerminology').checked ? 'true' : 'false');
  form.append('custom_vocab', $('customVocab').value);
  form.append('max_words_per_line', $('maxWords').value);
  form.append('compute_type', $('computeType').value);
  form.append('beam_size', $('beamSize').value);
  form.append('vad_filter', $('vadFilter').checked ? 'true' : 'false');
  form.append('use_correction', $('useCorrection').checked ? 'true' : 'false');

  try {
    const response = await fetch('/api/transcribe', { method: 'POST', body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Upload failed');
    currentJob = data.job_id;
    currentProjectId = data.project_id || null;
    currentProjectName = data.project_name || $('projectName').value.trim();
    if (currentProjectId) history.replaceState(null, '', `#project=${currentProjectId}`);
    if (pollHandle) clearInterval(pollHandle);
    pollHandle = setInterval(checkJob, 900);
    checkJob();
  } catch (err) {
    showError(err.message, true);
    $('generateBtn').disabled = false;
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
    const response = await fetch(`/api/jobs/${currentJob}`);
    const job = await response.json();
    setProgress(job.progress || 0, job.status === 'completed' ? 'Transcription complete' : 'Transcribing', job.message || 'Processing…');
    if (job.status === 'completed') {
      clearInterval(pollHandle);
      $('generateBtn').disabled = false;
      if (job.project_id) {
        await openProject(job.project_id, false, true);
      } else {
        segments = job.result.segments || [];
        $('liveCandidate').value = job.result.source_candidate || 'merged';
        $('liveScriptMode').value = job.result.script_mode || 'marathi_native';
        $('liveMaxWords').value = String(job.result.max_words_per_line || 4);
        const langLabel = (job.result.language || 'unknown').toUpperCase();
        $('resultMeta').textContent = `${job.filename} · ${langLabel} · ${segments.length} cues (${job.result.words?.length || 0} words)`;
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
      $('generateBtn').disabled = false;
    }
  } catch (err) {
    clearInterval(pollHandle);
    showError(err.message, true);
    $('generateBtn').disabled = false;
  }
}

function renderComparison(result) {
  $('compareWhisperText').textContent = result.whisper_raw_text || 'Not run in single-engine mode';
  if (result.hinglish_raw_text && !result.indic_raw_text) {
    $('compareSecondaryLabel').textContent = 'HINGLISH-CT2 RAW TRANSCRIPT (UNALTERED)';
    $('compareIndicText').textContent = result.hinglish_raw_text;
  } else {
    $('compareSecondaryLabel').textContent = 'AI4BHARAT RAW TRANSCRIPT (UNALTERED)';
    $('compareIndicText').textContent = result.indic_raw_text || 'Not run in single-engine mode';
  }
  $('compareFinalText').textContent = result.script_text || result.raw_text || '(empty)';

  if (result.use_correction) {
    $('finalCompareLabel').textContent = 'FINAL OUTPUT (MIXED-SCRIPT NORMALIZED + SAFE CLEANUP)';
  } else if (result.mixed_script_normalized) {
    $('finalCompareLabel').textContent = 'FINAL OUTPUT (MIXED-SCRIPT TERMINOLOGY NORMALIZED — RAW SPEECH PRESERVED)';
  } else {
    $('finalCompareLabel').textContent = 'FINAL OUTPUT (RAW ASR)';
  }

  const comp = result.comparison || {};
  const disagreements = comp.disagreements || [];
  $('disagreeCount').textContent = String(disagreements.length);
  $('comparisonBox').open = disagreements.length > 0;

  const dList = $('disagreementList');
  dList.innerHTML = '';
  if (!disagreements.length) {
    dList.innerHTML = '<span style="font-size:10px;color:#7c7f8a">No disagreements flagged (single-engine run or full agreement).</span>';
  } else {
    disagreements.forEach(d => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'disagree-pill';
      if (d.reason === 'uncertain_terminology') {
        btn.textContent = `[${timecode(d.start).slice(3, 8)}] Uncertain: "${d.indic_text}" (${d.whisper_text})`;
      } else {
        btn.textContent = `[${timecode(d.start).slice(3, 8)}] AI4B: "${d.indic_text}" vs Whisper: "${d.whisper_text}"`;
      }
      btn.addEventListener('click', () => seekPlayer(d.start));
      dList.appendChild(btn);
    });
  }

  const tList = $('termChangeList');
  tList.innerHTML = '';
  const changes = comp.terminology_changes || [];
  if (!changes.length) {
    tList.innerHTML = '<span style="font-size:10px;color:#7c7f8a">None</span>';
  } else {
    changes.forEach(c => {
      const span = document.createElement('span');
      span.className = 'term-pill';
      span.textContent = `${c.original} → ${c.normalized} (${c.reason})`;
      tList.appendChild(span);
    });
  }
}

function setupMediaPlayer(mediaInfo) {
  const wrap = $('mediaPreviewWrap');
  const vid = $('videoPlayer');
  const aud = $('audioPlayer');
  vid.classList.add('hidden');
  aud.classList.add('hidden');
  const mediaUrl = mediaInfo.mediaUrl || `/api/media/${mediaInfo.id}`;
  const activePlayer = mediaInfo.is_video ? vid : aud;
  activePlayer.src = mediaUrl;
  activePlayer.classList.remove('hidden');
  wrap.classList.remove('hidden');

  activePlayer.ontimeupdate = () => {
    const t = activePlayer.currentTime;
    const idx = segments.findIndex(s => t >= s.start && t <= s.end);
    $('liveCaption').textContent = idx >= 0 ? segments[idx].text : '—';
    const rows = $('segmentsBody').querySelectorAll('tr');
    rows.forEach((tr, i) => tr.classList.toggle('active-cue', i === idx));
  };
}

function seekPlayer(seconds) {
  const vid = $('videoPlayer');
  const aud = $('audioPlayer');
  const active = !vid.classList.contains('hidden') ? vid : aud;
  if (active && active.src) {
    active.currentTime = Math.max(0, Number(seconds) || 0);
    active.play().catch(() => {});
  }
}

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

function moveCue(idx, delta) {
  const targetIdx = idx + delta;
  if (targetIdx < 0 || targetIdx >= segments.length) return;
  const tmp = segments[idx];
  segments[idx] = segments[targetIdx];
  segments[targetIdx] = tmp;
  renderSegments();
  scheduleAutoSave(250);
}

function renderSegments() {
  const body = $('segmentsBody');
  body.innerHTML = '';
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

    [['start', 'time'], ['end', 'time'], ['text', 'text']].forEach(([key, cls]) => {
      const td = document.createElement('td');
      const input = document.createElement('input');
      input.className = cls;
      input.value = key === 'text' ? seg[key] : timecode(seg[key]);
      input.setAttribute('aria-label', `${key} for subtitle ${i + 1}`);
      input.addEventListener('input', () => {
        seg[key] = key === 'text' ? input.value : parseTime(input.value);
        scheduleAutoSave(key === 'text' ? 650 : 500);
      });
      input.addEventListener('blur', () => {
        seg[key] = key === 'text' ? input.value : parseTime(input.value);
        if (hasUnsavedChanges) flushPendingSave();
      });
      td.appendChild(input);
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });
  $('segmentCount').textContent = `${segments.length} subtitle cues`;
}

function renderDiagnostics(result) {
  const d = result.diagnostics || {};
  const gpuAfter = d.gpu_after && d.gpu_after.available
    ? `${d.gpu_after.memory_used_mb} / ${d.gpu_after.memory_total_mb} MB`
    : 'N/A';

  const items = [
    ['ENGINE / MODEL', `${d.engine || '-'} (${d.model_name || '-'})`],
    ['DEVICE / PRECISION', `${(d.device || '-').toUpperCase()} · ${d.compute_type || '-'}`],
    ['AUDIO DURATION', `${d.audio_duration_sec ?? 0}s`],
    ['EXTRACT / CACHE', `${d.audio_extract_sec ?? 0}s (${d.audio_cache_hit ? 'hit' : 'miss'})`],
    ['MODEL LOAD', `${d.model_load_sec ?? 0}s`],
    ['TRANSCRIBE TIME', `${d.transcribe_sec ?? 0}s (RTF ${d.realtime_factor ?? '-'})`],
    ['ALIGN + SEGMENT', `${((d.alignment_sec || 0) + (d.segmentation_sec || 0)).toFixed(3)}s`],
    ['TOTAL TIME', `${d.total_sec ?? 0}s`],
    ['GPU MEMORY', gpuAfter],
    ['WORDS -> CUES', `${d.word_count ?? 0} -> ${d.cue_count ?? 0}`],
  ];

  $('diagGrid').innerHTML = items.map(([k, v]) => `<div class="diag-item"><small>${k}</small><strong>${v}</strong></div>`).join('');
  const notes = (d.alignment_limitations || []).join(' ');
  $('alignmentNotes').textContent = notes ? `Alignment: ${d.alignment_method}. ${notes}` : '';
}

// Auto-save language / settings edits when inside an active project
['language', 'preserveTerminology', 'useCorrection', 'customVocab', 'liveScriptMode', 'liveMaxWords', 'liveCandidate'].forEach(id => {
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
      : `/api/jobs/${currentJob}/resegment`;
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source_candidate: $('liveCandidate').value,
        max_words_per_line: Number($('liveMaxWords').value),
        script_mode: $('liveScriptMode').value,
        preserve_terminology: $('preserveTerminology').checked,
        custom_vocab: $('customVocab').value,
        use_correction: $('useCorrection').checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Apply failed');
    segments = data.segments || [];
    $('compareFinalText').textContent = data.script_text || '';
    if (data.comparison) {
      renderComparison({ ...data, script_text: data.script_text });
    }
    renderSegments();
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
      : `/api/jobs/${currentJob}/export`;
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments, format }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Export failed');
    const a = document.createElement('a');
    a.href = data.download_url;
    a.download = `${currentProjectName || 'subtitles'}.${format}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } catch (err) {
    showError(err.message, false);
  }
});

function showError(message, showProgress = false) {
  $('errorBox').textContent = message;
  $('errorBox').classList.remove('hidden');
  if (showProgress) $('progressPanel').classList.remove('hidden');
}

initConfig();
