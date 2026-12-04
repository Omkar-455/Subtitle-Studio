const $ = (id) => document.getElementById(id);

// ---------- Preferences & Theme ----------
const PREFS_STORAGE_KEY = 'subtitleStudio.uiPrefs.v1';
const defaultPrefs = {
  theme: 'light',
  maxWords: '4',
  writingStyle: 'mixed',
  exportFormat: 'srt',
  performanceProfile: 'best_quality',
  projectsView: 'list',
  devMode: false,
};

function loadUiPrefs() {
  try {
    const raw = localStorage.getItem(PREFS_STORAGE_KEY);
    if (!raw) return { ...defaultPrefs };
    return { ...defaultPrefs, ...JSON.parse(raw) };
  } catch (_) {
    return { ...defaultPrefs };
  }
}

function saveUiPrefs(patch) {
  const next = { ...uiPrefs, ...patch };
  uiPrefs = next;
  try {
    localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(next));
  } catch (_) { }
  return next;
}

let uiPrefs = loadUiPrefs();

function applyTheme(theme) {
  const clean = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', clean);
  if ($('prefTheme')) $('prefTheme').value = clean;
  drawTimeline();
}

// ---------- Centralized Local / Desktop / Hosted API Client ----------
const LOCAL_HOSTNAMES = new Set(['127.0.0.1', 'localhost', '[::1]']);
const TAURI_HOSTNAMES = new Set(['tauri.localhost']);
const isTauriDesktop = Boolean(
  (typeof window !== 'undefined' && (window.__TAURI_INTERNALS__ || window.__TAURI__))
  || TAURI_HOSTNAMES.has(window.location.hostname)
  || window.location.protocol === 'tauri:'
);
const LOCAL_BACKEND_ORIGIN = 'http://127.0.0.1:8000';
const HOSTED_BACKEND_STORAGE_KEY = 'subtitleStudio.hostedBackendUrl.v1';
const CLIENT_HEADER_NAME = 'X-Subtitle-Studio-Client';
const CLIENT_HEADER_VALUE = 'subtitle-studio-web';
const TOKEN_HEADER_NAME = 'X-Subtitle-Studio-Token';

function normalizeLoopbackBackendUrl(raw) {
  const txt = String(raw || '').trim();
  if (!txt) return '';
  let cand = txt;
  if (/^\d{2,5}$/.test(cand)) {
    cand = `http://127.0.0.1:${cand}`;
  } else if (/^(127\.0\.0\.1|localhost|\[::1\]):\d{2,5}$/i.test(cand)) {
    cand = `http://${cand}`;
  }
  const parsed = new URL(cand);
  if (parsed.protocol !== 'http:') {
    throw new Error('Local backend URL must use http:// on loopback.');
  }
  if (!LOCAL_HOSTNAMES.has(parsed.hostname.toLowerCase())) {
    throw new Error('Only local loopback addresses (127.0.0.1, localhost, [::1]) are permitted.');
  }
  const portNum = parsed.port ? Number(parsed.port) : 80;
  if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
    throw new Error('Invalid local backend port number.');
  }
  return `${parsed.protocol}//${parsed.host}`;
}

function parseHostedBackendSpec(rawInput) {
  const raw = String(rawInput || '').trim();
  if (!raw) return { baseUrl: LOCAL_BACKEND_ORIGIN, token: '' };
  try {
    if (/^https?:\/\//i.test(raw) && (raw.includes('#') || raw.includes('?'))) {
      const full = new URL(raw);
      const hashParams = new URLSearchParams((full.hash || '').replace(/^#/, ''));
      const queryParams = full.searchParams;
      const bParam = hashParams.get('backend') || queryParams.get('backend');
      const pParam = hashParams.get('port') || queryParams.get('port');
      const tParam = hashParams.get('token') || '';
      if (bParam || pParam) {
        return {
          baseUrl: normalizeLoopbackBackendUrl(bParam || pParam),
          token: tParam.trim(),
        };
      }
    }
  } catch (err) {
    if (/loopback|port/i.test(String(err?.message || ''))) throw err;
  }
  return { baseUrl: normalizeLoopbackBackendUrl(raw), token: '' };
}

function loadSavedHostedBackendUrl() {
  try {
    const saved = localStorage.getItem(HOSTED_BACKEND_STORAGE_KEY);
    if (saved) return normalizeLoopbackBackendUrl(saved);
  } catch (_) { }
  return LOCAL_BACKEND_ORIGIN;
}

function saveHostedBackendUrl(url) {
  try {
    localStorage.setItem(HOSTED_BACKEND_STORAGE_KEY, url);
  } catch (_) { }
}

const errorHistory = [];

function recordDeveloperLog(msg) {
  const stamp = new Date().toLocaleTimeString();
  errorHistory.unshift(`[${stamp}] ${msg}`);
  if (errorHistory.length > 40) errorHistory.pop();
  if ($('devErrorLog')) {
    $('devErrorLog').textContent = errorHistory.length ? errorHistory.join('\n') : 'No errors recorded in this session.';
  }
}

async function invokeTauri(cmd, args = {}) {
  const internals = window.__TAURI_INTERNALS__;
  if (internals && typeof internals.invoke === 'function') {
    return await internals.invoke(cmd, args);
  }
  const core = window.__TAURI__?.core;
  if (core && typeof core.invoke === 'function') {
    return await core.invoke(cmd, args);
  }
  throw new Error('Tauri IPC bridge unavailable.');
}

const apiClient = {
  isDesktopApp: isTauriDesktop,
  isHostedOrigin: !isTauriDesktop && !LOCAL_HOSTNAMES.has(window.location.hostname),
  baseUrl: (!isTauriDesktop && !LOCAL_HOSTNAMES.has(window.location.hostname)) ? loadSavedHostedBackendUrl() : '',
  authToken: '',
  connected: false,
  hadHealthySession: false,

  setDesktopBackend(baseUrl, token) {
    this.isDesktopApp = true;
    this.isHostedOrigin = false;
    this.baseUrl = baseUrl ? String(baseUrl).replace(/\/+$/, '') : '';
    this.authToken = String(token || '');
  },

  setHostedBackend(baseUrl, token = '') {
    const clean = normalizeLoopbackBackendUrl(baseUrl || LOCAL_BACKEND_ORIGIN);
    this.isDesktopApp = false;
    this.isHostedOrigin = true;
    this.baseUrl = clean;
    this.authToken = String(token || '').trim();
    saveHostedBackendUrl(clean);
    if ($('hostedBackendInput')) $('hostedBackendInput').value = clean;
    if ($('settingsHostedBackendInput')) $('settingsHostedBackendInput').value = clean;
    return clean;
  },

  validateBaseUrl() {
    if (this.isDesktopApp) {
      if (!this.baseUrl) return false;
      try {
        const parsed = new URL(this.baseUrl);
        return LOCAL_HOSTNAMES.has(parsed.hostname) && Number(parsed.port) > 0;
      } catch (_) {
        return false;
      }
    }
    return true;
  },

  url(path) {
    const raw = String(path || '');
    let built;
    if (/^https?:\/\//i.test(raw)) {
      if (this.isHostedOrigin && !raw.startsWith(this.baseUrl)) {
        throw new Error(`Invalid or unavailable backend address: ${raw}`);
      }
      built = raw;
    } else {
      if (this.isDesktopApp && !this.validateBaseUrl()) {
        throw new Error(`Invalid or unavailable backend address (${this.baseUrl || 'not assigned'}).`);
      }
      const cleanPath = raw.startsWith('/') ? raw : `/${raw}`;
      built = `${this.baseUrl}${cleanPath}`;
    }
    if (
      this.authToken
      && (/\/media(\/|\?|$)/.test(built) || /\/thumbnail(\?|$)/.test(built) || /\/download\//.test(built))
      && !/[?&]token=/.test(built)
    ) {
      const sep = built.includes('?') ? '&' : '?';
      built = `${built}${sep}token=${encodeURIComponent(this.authToken)}`;
    }
    return built;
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
      headers.set(CLIENT_HEADER_NAME, this.isDesktopApp ? 'subtitle-studio-desktop' : CLIENT_HEADER_VALUE);
    }
    if (this.authToken && !headers.has(TOKEN_HEADER_NAME)) {
      headers.set(TOKEN_HEADER_NAME, this.authToken);
    }
    const { timeoutMs, signal: externalSignal, ...fetchRest } = options;
    let timeoutId = null;
    let ctrl = null;
    let activeSignal = externalSignal;
    if (typeof timeoutMs === 'number' && timeoutMs > 0 && !externalSignal && typeof AbortController !== 'undefined') {
      ctrl = new AbortController();
      activeSignal = ctrl.signal;
      timeoutId = setTimeout(() => ctrl.abort(), timeoutMs);
    }
    const init = {
      ...fetchRest,
      headers,
      signal: activeSignal,
      mode: (this.isHostedOrigin || this.isDesktopApp) ? 'cors' : (options.mode || 'same-origin'),
      credentials: 'omit',
    };
    if (this.isHostedOrigin) {
      init.targetAddressSpace = 'loopback';
    }
    try {
      return await fetch(targetUrl, init);
    } catch (err) {
      if (init.targetAddressSpace && err instanceof TypeError && /targetAddressSpace/i.test(String(err.message || ''))) {
        const fallbackInit = { ...init };
        delete fallbackInit.targetAddressSpace;
        return await fetch(targetUrl, fallbackInit);
      }
      throw err;
    } finally {
      if (timeoutId !== null) clearTimeout(timeoutId);
    }
  },

  async _classifyDesktopFetchFailure(err, path) {
    if (err && (err.name === 'AbortError' || /aborted|timed out/i.test(String(err.message || '')))) {
      return path === '/api/health'
        ? 'Backend health check timed out before the local service responded.'
        : 'API request failed: local backend timed out.';
    }
    if (isTauriDesktop) {
      try {
        const conn = await invokeTauri('get_backend_connection');
        if (conn) {
          if (conn.status === 'not_started') {
            return `Backend not started: ${conn.last_error || 'Sidecar process was not launched.'}`;
          }
          if (conn.status === 'crashed' || conn.status === 'stopped') {
            const detail = conn.last_error || (conn.log_path ? `See log: ${conn.log_path}` : 'No error details available.');
            return this.hadHealthySession
              ? `Backend process unexpectedly stopped: ${detail}`
              : `Backend startup failed: ${detail}`;
          }
          if (!conn.base_url) {
            return 'Invalid or unavailable backend address: local backend port has not been assigned yet.';
          }
        }
      } catch (_) {
        // Fall back to address message below if IPC is unavailable
      }
    }
    if (!this.validateBaseUrl()) {
      return `Invalid or unavailable backend address (${this.baseUrl || 'not assigned'}).`;
    }
    return this.hadHealthySession
      ? `Backend process unexpectedly stopped or became unreachable at ${this.baseUrl}.`
      : `Invalid or unavailable backend address (${this.baseUrl || 'http://127.0.0.1:8000'}): ${err?.message || err}`;
  },

  async requestJson(path, options = {}, { allowDisconnected = false } = {}) {
    if (this.isHostedOrigin && !this.connected && !allowDisconnected) {
      throw new Error('Not connected to this computer. Click "Connect to this computer" to connect.');
    }
    if (this.isDesktopApp && !this.connected && !allowDisconnected) {
      throw new Error('Backend not ready yet. Waiting for local Subtitle Studio service.');
    }
    let res;
    try {
      res = await this._rawFetch(path, options);
    } catch (err) {
      if (this.isHostedOrigin) {
        const permState = await this.checkLocalNetworkPermission();
        this.setConnectionState('disconnected');
        if (permState === 'denied') {
          throw new Error(
            'Chrome blocked Local Network Access. Allow Local network access in site settings for this page, then click Connect again.'
          );
        }
        throw new Error(
          `Could not reach local backend at ${this.baseUrl || LOCAL_BACKEND_ORIGIN}. Start Subtitle Studio on this computer (or enter the Desktop Pairing URL / local port) and allow Chrome Local Network Access if prompted.`
        );
      }
      this.setConnectionState('disconnected');
      const detailed = await this._classifyDesktopFetchFailure(err, path);
      throw new Error(detailed);
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = typeof data.detail === 'string' ? data.detail : `HTTP ${res.status}`;
      throw new Error(`API request failed (${res.status}): ${msg}`);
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

  sanitizeFilename(name, fallback = 'subtitles.srt') {
    const clean = String(name || '')
      .replace(/[<>:"/\\|?*\x00-\x1F]+/g, '_')
      .trim()
      .replace(/^[._\s]+|[.\s]+$/g, '');
    return clean || fallback;
  },

  async downloadFile(downloadPath, filename) {
    if (this.isHostedOrigin && !this.connected) {
      throw new Error('Not connected to local backend.');
    }
    const res = await this._rawFetch(downloadPath, { method: 'GET' });
    if (!res.ok) throw new Error(`Export download failed (${res.status})`);
    const cleanFilename = this.sanitizeFilename(filename, 'subtitles.srt');
    const blob = await res.blob();
    if (isTauriDesktop && (window.__TAURI_INTERNALS__ || window.__TAURI__?.core)) {
      try {
        const bytes = Array.from(new Uint8Array(await blob.arrayBuffer()));
        const savedPath = await invokeTauri('save_export_file', {
          filename: cleanFilename,
          bytes,
        });
        if (!savedPath) {
          return { saved: false, cancelled: true, path: null };
        }
        return { saved: true, cancelled: false, path: savedPath };
      } catch (ipcErr) {
        if (!/save_export_file/i.test(String(ipcErr?.message || ipcErr || ''))) {
          throw ipcErr;
        }
        // Fallback to browser download below only if native command is unavailable
      }
    }
    const objUrl = URL.createObjectURL(blob);
    try {
      const a = document.createElement('a');
      a.href = objUrl;
      a.download = cleanFilename;
      a.style.display = 'none';
      document.body.appendChild(a);
      a.click();
      a.remove();
      return { saved: true, cancelled: false, path: cleanFilename };
    } finally {
      setTimeout(() => URL.revokeObjectURL(objUrl), 2500);
    }
  },

  sendKeepaliveSave(projectId, payload) {
    const savePath = `/api/projects/${encodeURIComponent(projectId)}/save`;
    const targetUrl = this.url(savePath);
    if (!this.isHostedOrigin && !this.authToken && navigator.sendBeacon) {
      const ok = navigator.sendBeacon(targetUrl, new Blob([payload], { type: 'application/json' }));
      if (ok) return;
    }
    if (this.isHostedOrigin && !this.connected) return;
    this._rawFetch(savePath, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: payload,
      keepalive: true,
    }).catch(() => { });
  },

  setConnectionState(state) {
    this.connected = state === 'connected';
    const label = state === 'connected' ? 'Connected' : (state === 'connecting' ? 'Connecting…' : 'Disconnected');

    [$('connectionDot'), $('headerDot'), $('settingsConnDot')].forEach((dot) => {
      if (!dot) return;
      dot.classList.remove('disconnected', 'connecting');
      if (state === 'disconnected') dot.classList.add('disconnected');
      if (state === 'connecting') dot.classList.add('connecting');
    });

    if ($('connectionStatusText')) $('connectionStatusText').textContent = label;
    if ($('headerConnText')) $('headerConnText').textContent = label;
    if ($('mobileConnBadge')) $('mobileConnBadge').textContent = label;
    if ($('settingsConnState')) $('settingsConnState').textContent = label;

    [$('connectionPill'), $('settingsConnPill')].forEach((pill) => {
      if (pill) pill.classList.toggle('disconnected', state === 'disconnected');
    });

    if ($('settingsConnDesc')) {
      $('settingsConnDesc').textContent = this.connected
        ? (this.isDesktopApp ? 'Authenticated desktop processing engine active on this device.'
          : (this.isHostedOrigin ? 'Connected to http://127.0.0.1:8000 on this device.' : 'Connected on this device.'))
        : (state === 'connecting' ? 'Starting local processing service and waiting for health check…'
          : 'Waiting to connect to local processing engine.');
    }
    if ($('settingsHostedInstructions')) {
      $('settingsHostedInstructions').classList.toggle('hidden', this.isDesktopApp);
    }

    if ($('settingsConnectBtn')) {
      $('settingsConnectBtn').textContent = this.isDesktopApp
        ? (this.connected ? 'Restart Service' : 'Restart & Reconnect')
        : (this.connected ? 'Reconnect' : 'Connect to this computer');
      $('settingsConnectBtn').disabled = state === 'connecting';
    }

    if (this.isHostedOrigin) {
      $('connectionPill').classList.remove('hidden');
      $('connectLocalBtn').classList.remove('hidden');
      $('connectLocalBtn').textContent = this.connected ? 'Reconnect' : 'Connect to this computer';
      $('connectLocalBtn').disabled = state === 'connecting';
      if ($('bannerConnectBtn')) $('bannerConnectBtn').disabled = state === 'connecting';
      $('localConnectBanner').classList.toggle('hidden', this.connected);
    } else if (this.isDesktopApp) {
      $('connectionPill').classList.remove('hidden');
      $('connectLocalBtn').classList.add('hidden');
      $('localConnectBanner').classList.add('hidden');
    } else {
      $('connectionPill').classList.add('hidden');
      $('connectLocalBtn').classList.add('hidden');
      $('localConnectBanner').classList.add('hidden');
    }

    updateGenerateButtonState();
  },
};

// ---------- Application State ----------
const SUPPORTED_EXTS = new Set(['.mp4', '.mov', '.mkv', '.webm', '.avi', '.mp3', '.wav', '.m4a', '.aac', '.flac', '.ogg']);
const VIDEO_EXTS = new Set(['.mp4', '.mov', '.mkv', '.webm', '.avi']);

let selectedFile = null;
let selectedFileValid = false;
let selectedFileDurationSec = null;
let fileSelectionSeq = 0;
let activeSubmissionSeq = 0;
let projectNameAutoFilled = false;
let jobInFlight = false;
let currentJob = null;
let currentProjectId = null;
let currentProjectName = '';
let currentProjectLanguage = 'auto';
let currentProjectDetectedLanguage = '';
let currentDurationSec = 0;
let segments = [];
let pollHandle = null;

let saveDebounceTimer = null;
let hasUnsavedChanges = false;
let isSaving = false;
let isExporting = false;
let latestSaveSeq = 0;
let pendingRenameId = null;
let pendingDeleteId = null;
let allProjectsCache = [];
let openRowMenuEl = null;

let selectedWordLoc = null; // { cueIdx, wordIdx }
let undoStack = [];
let redoStack = [];
let waveformPeaks = [];
let findQuery = '';
let findMatches = [];
let findCursor = -1;
let lastActiveCueIdx = -1;
let lastHealthSnapshot = null;

// Internal backend defaults preserved without exposing AI configuration controls
let backendDefaults = {
  engine: 'auto_route',
  performance_profile: 'best_quality',
  compute_type: 'auto',
  beam_size: 2,
  vad_filter: true,
  enable_punctuation: true,
  enable_forced_alignment: true,
};
let activeDownloadJobId = null;
let downloadPollTimer = null;

// ---------- Spoken Language & Mixed-Script Mapping ----------
const LANGUAGE_LABELS = {
  auto: 'Auto Detect',
  mr: 'Marathi',
  marathi: 'Marathi',
  hi: 'Hindi',
  hindi: 'Hindi',
  en: 'English',
  english: 'English',
  marathi_english: 'Marathi + English',
  hindi_english: 'Hindi + English',
  hinglish: 'Hinglish',
};

const SCRIPT_MODE_LABELS = {
  preserve_mixed: 'Preserve Mixed Language',
  native: 'Native Script',
  roman: 'Roman Script',
  marathi_native: 'Native Script',
  marathi_roman: 'Roman Script',
  marathi_english: 'Marathi + English',
  marathi_roman_mixed: 'Roman Marathi + English',
  hindi_native: 'Native Script',
  hindi_roman: 'Roman Script',
  hindi_english: 'Hindi + English',
  english: 'English',
  hinglish: 'Roman Hinglish',
  roman_hinglish: 'Roman Hinglish',
};

const DEFAULT_SCRIPT_OPTIONS = {
  auto: [
    { value: 'preserve_mixed', label: 'Preserve Mixed Language (recommended)', example: 'Keeps Marathi/Hindi in Devanagari and English words in English.' },
    { value: 'native', label: 'Native Script', example: 'Outputs the detected Indian language in native script.' },
    { value: 'roman', label: 'Roman Script', example: 'Transliterates Devanagari speech cleanly into readable Roman script.' },
  ],
  marathi: [
    { value: 'marathi_native', label: 'Native Script', example: 'Standard Marathi Devanagari script.' },
    { value: 'marathi_roman', label: 'Roman Script', example: 'Transliterates Marathi Devanagari into Roman Marathi.' },
    { value: 'marathi_english', label: 'Marathi + English', example: 'आज आपण एक important topic discuss करणार आहोत.' },
    { value: 'marathi_roman_mixed', label: 'Roman Marathi + English', example: 'Aaj apan ek important topic discuss karnaar aahot.' },
  ],
  hindi: [
    { value: 'hindi_native', label: 'Native Script', example: 'Standard Hindi Devanagari script.' },
    { value: 'hindi_roman', label: 'Roman Script', example: 'Transliterates Hindi Devanagari into Roman Hindi.' },
    { value: 'hindi_english', label: 'Hindi + English', example: 'आज हम एक important topic discuss करने वाले हैं।' },
    { value: 'hinglish', label: 'Roman Hinglish', example: 'Aaj hum ek important topic discuss karne wale hain.' },
  ],
  marathi_english: [
    { value: 'marathi_english', label: 'Marathi + English', example: 'आज आपण एक important topic discuss करणार आहोत.' },
    { value: 'marathi_roman_mixed', label: 'Roman Marathi + English', example: 'Aaj apan ek important topic discuss karnaar aahot.' },
  ],
  hindi_english: [
    { value: 'hindi_english', label: 'Hindi + English', example: 'आज हम एक important topic discuss करने वाले हैं।' },
    { value: 'hinglish', label: 'Roman Hinglish', example: 'Aaj hum ek important topic discuss karne wale hain.' },
  ],
  hinglish: [
    { value: 'hinglish', label: 'Roman Hinglish', example: 'Aaj hum ek important topic discuss karne wale hain.' },
    { value: 'hindi_english', label: 'Hindi + English', example: 'आज हम एक important topic discuss करने वाले हैं।' },
  ],
  english: [
    { value: 'english', label: 'English', example: 'Standard English subtitles.' },
  ],
};

let languageScriptOptions = { ...DEFAULT_SCRIPT_OPTIONS };

function normalizeLangKey(langValue) {
  const l = String(langValue || 'auto').toLowerCase().trim();
  if (l === 'mr') return 'marathi';
  if (l === 'hi') return 'hindi';
  if (l === 'en') return 'english';
  return languageScriptOptions[l] ? l : 'auto';
}

function getWritingStyleChoices(langValue) {
  return languageScriptOptions[normalizeLangKey(langValue)] || languageScriptOptions.auto;
}

function formatLanguageLabel(code) {
  const c = String(code || 'auto').toLowerCase().trim();
  return LANGUAGE_LABELS[c] || c.toUpperCase();
}

function formatScriptModeLabel(mode) {
  const m = String(mode || '').toLowerCase().trim();
  return SCRIPT_MODE_LABELS[m] || m || 'Native Script';
}

function updateScriptModeHint() {
  const sel = $('scriptMode');
  const hint = $('scriptModeExample');
  if (!sel || !hint) return;
  const choices = getWritingStyleChoices($('language').value);
  const found = choices.find((c) => c.value === sel.value) || choices[0];
  hint.textContent = found?.example || '';
}

function updateCreateSummary() {
  const box = $('createSummaryBox');
  const note = $('createReadyHint');
  if (!box) return;
  const langLabel = formatLanguageLabel($('language').value);
  const scriptLabel = formatScriptModeLabel($('scriptMode').value);
  const words = $('maxWords').value || '4';
  if (selectedFile && selectedFileValid) {
    const durPart = selectedFileDurationSec ? ` · ${formatDuration(selectedFileDurationSec)}` : '';
    box.textContent = `${langLabel} · ${scriptLabel} · ${words} words/cue${durPart}`;
    if (note) note.textContent = `Ready to transcribe ${selectedFile.name}.`;
  } else {
    box.textContent = `${langLabel} · ${scriptLabel} · ${words} words/cue`;
    if (note) note.textContent = 'Select a video or audio file to generate subtitles.';
  }
}

function populateScriptSelect(selectEl, langValue, preferredValue = null) {
  if (!selectEl) return;
  const choices = getWritingStyleChoices(langValue);
  const current = preferredValue || selectEl.value;
  selectEl.innerHTML = '';
  choices.forEach((opt) => {
    const o = document.createElement('option');
    o.value = opt.value;
    o.textContent = opt.label;
    selectEl.appendChild(o);
  });

  if (choices.some((c) => c.value === current)) {
    selectEl.value = current;
  } else if (uiPrefs.writingStyle === 'roman') {
    const romanChoice = choices.find((c) => c.value.includes('roman') || c.value === 'hinglish');
    selectEl.value = romanChoice ? romanChoice.value : choices[0].value;
  } else if (uiPrefs.writingStyle === 'native') {
    const nativeChoice = choices.find((c) => c.value === 'native' || c.value.endsWith('_native'));
    selectEl.value = nativeChoice ? nativeChoice.value : choices[0].value;
  } else {
    const mixedChoice = choices.find((c) => c.value === 'preserve_mixed' || c.value === 'marathi_english' || c.value === 'hindi_english');
    selectEl.value = mixedChoice ? mixedChoice.value : choices[0].value;
  }

  if (selectEl === $('scriptMode')) {
    updateScriptModeHint();
    updateCreateSummary();
  }
}

function updateNewProjectActionStates() {
  const errVisible = Boolean($('errorBox') && !$('errorBox').classList.contains('hidden'));
  const hasTransientWork = Boolean(selectedFile || $('projectName')?.value?.trim() || currentJob || jobInFlight || errVisible || currentProjectId);
  if ($('newTranscriptionBtn')) {
    $('newTranscriptionBtn').classList.toggle('hidden', !hasTransientWork);
  }
  if ($('resetFormBtn')) {
    const isDefaultLang = $('language')?.value === 'auto';
    const isDefaultWords = $('maxWords')?.value === (uiPrefs.maxWords || '4');
    const isDefaultEnh = $('audioEnhancement')?.value === (backendDefaults.audio_enhancement || 'auto');
    const canReset = hasTransientWork || !isDefaultLang || !isDefaultWords || !isDefaultEnh;
    $('resetFormBtn').disabled = !canReset;
  }
}

function updateGenerateButtonState() {
  if ($('generateBtn')) {
    $('generateBtn').disabled = jobInFlight || !selectedFile || !selectedFileValid || ((apiClient.isHostedOrigin || apiClient.isDesktopApp) && !apiClient.connected);
  }
  updateNewProjectActionStates();
}

// ---------- Connection & Config Initialization ----------
function formatGb(gb) {
  return typeof gb === 'number' && !Number.isNaN(gb) ? `${gb.toFixed(1)} GB` : '—';
}

function renderDesktopHardwareAndPacks(status) {
  if (!status || typeof status !== 'object') return;
  const hw = status.hardware || {};
  const rt = status.runtime_profile || {};
  const packs = status.packs || {};
  const summary = status.summary || {};
  const storage = status.storage || {};

  const primaryGpu = hw.primary_gpu || {};
  const caps = hw.capabilities || {};
  const hwHeadline = primaryGpu.gpu_detected && primaryGpu.model
    ? `${primaryGpu.model} (${primaryGpu.vram_total_mb || '?'} MB) · ${hw.physical_cores || '?'} CPU cores · ${formatGb(hw.ram_total_gb)} RAM`
    : `${hw.processor_model || 'CPU'} · ${hw.physical_cores || '?'} cores · ${formatGb(hw.ram_total_gb)} RAM`;
  const accelText = caps.cuda_inference_verified
    ? 'GPU acceleration verified'
    : (rt.reason || 'Adaptive CPU execution');

  if ($('settingsHwSummary')) {
    $('settingsHwSummary').textContent = `${hwHeadline} — ${accelText} (${rt.profile || 'balanced'}).`;
  }

  const packList = Object.values(packs);
  const installedPacks = packList.filter((p) => p.installed).map((p) => p.label);
  if ($('settingsPackSummary')) {
    const reuseNote = summary.storage_saved_by_reuse_mb > 0
      ? ` (${Math.round(summary.storage_saved_by_reuse_mb)} MB reused without duplicates)`
      : '';
    $('settingsPackSummary').textContent = installedPacks.length
      ? `Ready offline: ${installedPacks.join(', ')}${reuseNote}.`
      : 'No offline language packs installed yet. Click Manage language packs to set up.';
  }

  if ($('settingsStorageSummary') && storage.sizes_mb) {
    $('settingsStorageSummary').textContent = `${Math.round(storage.sizes_mb.models || 0)} MB models · ${Math.round(storage.sizes_mb.projects || 0)} MB projects · ${formatGb(storage.disk_free_gb)} disk free.`;
  }
  if ($('settingsPathsSummary') && storage.models_dir) {
    const deps = Array.isArray(storage.legacy_repo_dependencies) ? storage.legacy_repo_dependencies : [];
    const depWarn = deps.length
      ? ` · Note: ${deps.length} model(s) currently linked from repo folder`
      : '';
    $('settingsPathsSummary').textContent = `Models: ${storage.models_dir} · Projects: ${storage.projects_dir || '—'}${depWarn}`;
  }
  if ($('moveModelsDirBtn') && isTauriDesktop) {
    $('moveModelsDirBtn').classList.remove('hidden');
  }
  if ($('desktopPairRow') && isTauriDesktop) {
    $('desktopPairRow').classList.remove('hidden');
    if ($('desktopPairDesc') && apiClient.baseUrl) {
      $('desktopPairDesc').textContent = `Desktop sidecar active at ${apiClient.baseUrl} (token-protected loopback).`;
    }
  }

  if ($('onboardingHwTitle')) {
    $('onboardingHwTitle').textContent = hwHeadline;
  }
  if ($('onboardingHwMeta')) {
    const profileLabel = String(rt.profile || 'best_quality').replace(/_/g, ' ');
    $('onboardingHwMeta').textContent = `Recommended profile: ${profileLabel} · ${accelText}`;
  }
  if ($('onboardingHwBadge')) {
    const ok = Boolean(caps.cuda_inference_verified || caps.coreml_verified || caps.directml_verified);
    $('onboardingHwBadge').textContent = ok ? 'Accelerated' : 'CPU Ready';
    $('onboardingHwBadge').classList.toggle('ready', ok);
  }
  if ($('onboardingStorageBox') && storage.models_dir) {
    const totalMb = Math.round(summary.total_disk_mb || 0);
    const savedMb = Math.round(summary.storage_saved_by_reuse_mb || 0);
    const savedPart = savedMb > 0 ? ` · ${savedMb} MB reused from existing cache` : '';
    $('onboardingStorageBox').textContent = `Model folder: ${storage.models_dir} · ${totalMb} MB active · ${formatGb(storage.disk_free_gb)} free${savedPart}`;
  }

  renderPackCards(packs);
}

function renderPackCards(packs) {
  const grid = $('onboardingPacksGrid');
  if (!grid) return;
  const prevChecked = new Set(
    Array.from(grid.querySelectorAll('input[type="checkbox"]:checked')).map((el) => el.value)
  );
  grid.innerHTML = '';
  Object.values(packs || {}).forEach((pack) => {
    const card = document.createElement('label');
    card.className = `pack-card${pack.installed ? ' installed' : ''}`;
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.value = pack.id;
    cb.disabled = Boolean(pack.installed);
    cb.checked = Boolean(pack.installed) || prevChecked.has(pack.id) || (prevChecked.size === 0 && !pack.installed && pack.id !== 'hinglish');

    const body = document.createElement('div');
    body.className = 'pack-card-body';

    const titleRow = document.createElement('div');
    titleRow.className = 'pack-card-head';
    const title = document.createElement('strong');
    title.textContent = pack.label;
    const badge = document.createElement('span');
    badge.className = `pack-status-badge${pack.installed ? ' ready' : ''}`;
    badge.textContent = pack.installed ? 'Installed' : `~${Math.round(pack.download_required_mb || 0)} MB`;
    titleRow.appendChild(title);
    titleRow.appendChild(badge);

    const desc = document.createElement('p');
    desc.className = 'pack-card-desc';
    desc.textContent = pack.description || '';

    body.appendChild(titleRow);
    body.appendChild(desc);
    card.appendChild(cb);
    card.appendChild(body);
    grid.appendChild(card);
  });
}

function openOnboardingModal() {
  if ($('onboardingModal')) $('onboardingModal').classList.remove('hidden');
}

function closeOnboardingModal() {
  if ($('onboardingModal')) $('onboardingModal').classList.add('hidden');
}

async function refreshDesktopSetupStatus({ autoOpenIfNeeded = false } = {}) {
  if (!apiClient.connected && apiClient.isHostedOrigin) return null;
  try {
    const status = await apiClient.getJson('/api/onboarding/status');
    renderDesktopHardwareAndPacks(status);
    if (autoOpenIfNeeded && status.needs_onboarding) {
      openOnboardingModal();
    }
    return status;
  } catch (err) {
    recordDeveloperLog(`Setup status check failed: ${err.message}`);
    return null;
  }
}

let desktopMonitorTimer = null;

function ensureDesktopMonitor() {
  if (!isTauriDesktop || desktopMonitorTimer) return;
  desktopMonitorTimer = setInterval(async () => {
    try {
      const conn = await invokeTauri('get_backend_connection');
      if (!conn) return;
      if (conn.status === 'crashed' || conn.status === 'stopped' || conn.status === 'not_started') {
        if (apiClient.connected) {
          apiClient.setConnectionState('disconnected');
          const msg = conn.last_error
            ? `Backend process unexpectedly stopped: ${conn.last_error}`
            : 'Backend process unexpectedly stopped.';
          if ($('settingsConnDesc')) $('settingsConnDesc').textContent = msg;
          showError(msg, false);
        }
      }
    } catch (_) { }
  }, 5000);
}

async function waitForTauriBackendReady(maxWaitMs = 45000, { restartIfStopped = false } = {}) {
  const start = Date.now();
  let lastConn = null;
  let restarted = false;

  while (Date.now() - start < maxWaitMs) {
    try {
      let conn = await invokeTauri('get_backend_connection');
      if (restartIfStopped && !restarted && conn) {
        restarted = true;
        conn = await invokeTauri('restart_backend');
      }
      lastConn = conn;
      if (conn) {
        if (conn.status === 'not_started') {
          throw new Error(`Backend not started: ${conn.last_error || 'Sidecar executable missing or failed to launch.'}`);
        }
        if (conn.status === 'crashed') {
          const detail = conn.last_error || (conn.log_path ? `Log: ${conn.log_path}` : `Exit code: ${conn.exit_code}`);
          throw new Error(`Backend startup failed: ${detail}`);
        }
        if (conn.status === 'stopped') {
          throw new Error('Backend process unexpectedly stopped.');
        }
        if (conn.base_url) {
          apiClient.setDesktopBackend(conn.base_url, conn.token || '');
          if ($('onboardingBrowseImportBtn')) {
            $('onboardingBrowseImportBtn').classList.remove('hidden');
          }
          if (conn.status === 'ready') {
            return conn;
          }
          try {
            const probe = await apiClient.getJson('/api/health', { allowDisconnected: true, timeoutMs: 3000 });
            if (probe && probe.status === 'ok') {
              return conn;
            }
          } catch (_) {
            // Sidecar process is still starting up on the assigned loopback port.
          }
        }
      }
    } catch (err) {
      if (/^(Backend not started|Backend startup failed|Backend process unexpectedly stopped)/.test(String(err?.message || ''))) {
        throw err;
      }
    }
    await new Promise((r) => setTimeout(r, 300));
  }

  if (lastConn && !lastConn.base_url) {
    throw new Error('Backend health check timed out waiting for the local service address.');
  }
  throw new Error('Backend health check timed out before the local service responded.');
}

async function connectToLocalBackend({ userInitiated = false } = {}) {
  $('errorBox').classList.add('hidden');
  apiClient.setConnectionState('connecting');
  try {
    if (isTauriDesktop) {
      await waitForTauriBackendReady(45000, { restartIfStopped: userInitiated });
      ensureDesktopMonitor();
    }
    if (userInitiated && apiClient.isHostedOrigin) {
      const permState = await apiClient.checkLocalNetworkPermission();
      if (permState === 'denied') {
        throw new Error(
          'Local Network Access permission is blocked in Chrome. Allow Local network access in site settings and click Connect again.'
        );
      }
    }

    const h = await apiClient.getJson('/api/health', { allowDisconnected: true, timeoutMs: 8000 });
    if (!h || h.status !== 'ok') {
      throw new Error('API request failed: unexpected response from local backend health check.');
    }
    lastHealthSnapshot = h;
    apiClient.hadHealthySession = true;
    if (h.desktop_mode && isTauriDesktop) {
      apiClient.isDesktopApp = true;
      apiClient.isHostedOrigin = false;
    }
    apiClient.setConnectionState('connected');

    const cfg = await apiClient.getJson('/api/config');
    if (cfg.language_script_options && typeof cfg.language_script_options === 'object') {
      languageScriptOptions = { ...DEFAULT_SCRIPT_OPTIONS, ...cfg.language_script_options };
      populateScriptSelect($('scriptMode'), $('language').value, $('scriptMode').value);
    }
    const s = cfg.settings || {};
    const resolvedPerf = s.performance_profile || uiPrefs.performanceProfile || 'best_quality';
    backendDefaults = {
      engine: 'auto_route',
      performance_profile: resolvedPerf,
      compute_type: s.compute_type || 'auto',
      beam_size: s.beam_size || 2,
      vad_filter: typeof s.vad_filter === 'boolean' ? s.vad_filter : true,
      enable_punctuation: typeof s.enable_punctuation === 'boolean' ? s.enable_punctuation : true,
      enable_forced_alignment: typeof s.enable_forced_alignment === 'boolean' ? s.enable_forced_alignment : true,
    };
    if ($('prefPerfProfile') && $('prefPerfProfile').querySelector(`option[value="${resolvedPerf}"]`)) {
      $('prefPerfProfile').value = resolvedPerf;
    }
    if (s.audio_enhancement && $('audioEnhancement').querySelector(`option[value="${s.audio_enhancement}"]`)) {
      $('audioEnhancement').value = s.audio_enhancement;
    }

    renderDiagnosticsHealthFallback();
    await refreshDesktopSetupStatus({ autoOpenIfNeeded: !userInitiated && Boolean(h.desktop_mode && isTauriDesktop) });

    if (window.location.hash && window.location.hash.startsWith('#project=') && !currentProjectId) {
      await routeFromHash();
    } else if (!$('projectsView').classList.contains('hidden')) {
      await loadProjects($('projectSearch').value);
    }
  } catch (err) {
    apiClient.setConnectionState('disconnected');
    recordDeveloperLog(`Connection failed: ${err.message}`);
    if ($('settingsConnDesc') && apiClient.isDesktopApp) {
      $('settingsConnDesc').textContent = err.message;
    }
    if ($('localConnectMessage') && apiClient.isHostedOrigin) {
      $('localConnectMessage').textContent = err.message;
    }
    if (userInitiated || !apiClient.isHostedOrigin) {
      showError(err.message, false);
    }
  }
}

function parseInitialHostedPairing() {
  if (!apiClient.isHostedOrigin) return false;
  try {
    const hashParams = new URLSearchParams((window.location.hash || '').replace(/^#/, ''));
    const queryParams = new URLSearchParams(window.location.search || '');
    const backendRaw = hashParams.get('backend') || queryParams.get('backend') || hashParams.get('port') || queryParams.get('port');
    const tokenRaw = hashParams.get('token') || '';
    if (backendRaw) {
      apiClient.setHostedBackend(backendRaw, tokenRaw);
      if (window.location.hash.includes('backend=') || window.location.hash.includes('token=')) {
        history.replaceState(null, '', window.location.pathname + window.location.search);
      }
      return Boolean(tokenRaw);
    }
  } catch (err) {
    recordDeveloperLog(`Ignored invalid backend pairing parameter: ${err.message}`);
  }
  return false;
}

async function initApp() {
  applyTheme(uiPrefs.theme);
  $('prefTheme').value = uiPrefs.theme;
  $('prefMaxWords').value = uiPrefs.maxWords;
  $('prefWritingStyle').value = uiPrefs.writingStyle;
  $('prefExportFormat').value = uiPrefs.exportFormat;
  if ($('prefPerfProfile')) $('prefPerfProfile').value = uiPrefs.performanceProfile || 'best_quality';
  $('devModeToggle').checked = Boolean(uiPrefs.devMode);
  $('devDiagnosticsSection').classList.toggle('hidden', !uiPrefs.devMode);
  applyProjectsViewMode(uiPrefs.projectsView || 'list', false);

  $('maxWords').value = uiPrefs.maxWords;
  $('exportFormat').value = uiPrefs.exportFormat;
  populateScriptSelect($('scriptMode'), $('language').value);

  if (apiClient.isHostedOrigin) {
    const autoPaired = parseInitialHostedPairing();
    if ($('hostedBackendInput')) $('hostedBackendInput').value = apiClient.baseUrl || LOCAL_BACKEND_ORIGIN;
    if ($('settingsHostedBackendInput')) $('settingsHostedBackendInput').value = apiClient.baseUrl || LOCAL_BACKEND_ORIGIN;
    if ($('hostedPairRow')) $('hostedPairRow').classList.remove('hidden');
    if (autoPaired) {
      await connectToLocalBackend({ userInitiated: true });
    } else {
      apiClient.setConnectionState('disconnected');
    }
  } else {
    await connectToLocalBackend({ userInitiated: false });
  }
  await routeFromHash();
}

// ---------- Responsive Sidebar Drawer ----------
function openMobileDrawer() {
  $('sidebar').classList.add('open');
  $('sidebarBackdrop').classList.remove('hidden');
  $('sidebarBackdrop').classList.add('open');
}

function closeMobileDrawer() {
  $('sidebar').classList.remove('open');
  $('sidebarBackdrop').classList.remove('open');
  $('sidebarBackdrop').classList.add('hidden');
}

$('mobileMenuBtn').addEventListener('click', openMobileDrawer);
$('drawerCloseBtn').addEventListener('click', closeMobileDrawer);
$('sidebarBackdrop').addEventListener('click', closeMobileDrawer);

// ---------- Navigation & Views ----------
function closeOpenRowMenus() {
  if (openRowMenuEl) {
    openRowMenuEl.classList.add('hidden');
    openRowMenuEl = null;
  }
}
document.addEventListener('click', (e) => {
  if (openRowMenuEl && !openRowMenuEl.parentElement.contains(e.target)) {
    closeOpenRowMenus();
  }
});

function setActiveNav(mode) {
  closeMobileDrawer();
  closeOpenRowMenus();
  ['navNew', 'navProjects', 'navSettings'].forEach((id) => $(id).classList.remove('active'));
  ['setupSection', 'progressPanel', 'projectsView', 'editorPanel', 'settingsView'].forEach((id) => $(id).classList.add('hidden'));

  if (mode === 'projects') {
    $('navProjects').classList.add('active');
    $('projectsView').classList.remove('hidden');
  } else if (mode === 'editor') {
    $('editorPanel').classList.remove('hidden');
    $('editorProjectTitleInput').value = currentProjectName || 'Untitled project';
  } else if (mode === 'settings') {
    $('navSettings').classList.add('active');
    $('settingsView').classList.remove('hidden');
  } else if (mode === 'progress') {
    $('navNew').classList.add('active');
    $('progressPanel').classList.remove('hidden');
  } else {
    $('navNew').classList.add('active');
    $('setupSection').classList.remove('hidden');
  }
}

async function navigateTo(mode, updateHash = true) {
  await flushPendingSave();
  $('errorBox').classList.add('hidden');
  if (mode === 'projects') {
    if (updateHash) history.replaceState(null, '', '#projects');
    setActiveNav('projects');
    await loadProjects($('projectSearch').value);
  } else if (mode === 'settings') {
    if (updateHash) history.replaceState(null, '', '#settings');
    setActiveNav('settings');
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
  if (h === '#settings') {
    await navigateTo('settings', false);
    return;
  }
  if ((apiClient.isHostedOrigin || apiClient.isDesktopApp) && !apiClient.connected) {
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
$('navSettings').addEventListener('click', (e) => { e.preventDefault(); navigateTo('settings'); });
$('projectsNewBtn').addEventListener('click', () => { startNewTranscription({ resetConfig: false }); });
$('emptyNewBtn').addEventListener('click', () => { startNewTranscription({ resetConfig: false }); });
$('backToProjectsBtn').addEventListener('click', () => navigateTo('projects'));
if ($('editorNewTranscriptionBtn')) {
  $('editorNewTranscriptionBtn').addEventListener('click', () => { startNewTranscription({ resetConfig: false }); });
}
if ($('newTranscriptionBtn')) {
  $('newTranscriptionBtn').addEventListener('click', () => { startNewTranscription({ resetConfig: false }); });
}
if ($('resetFormBtn')) {
  $('resetFormBtn').addEventListener('click', () => { resetNewProjectForm({ resetConfig: true, cancelRunning: true, clearError: true }); });
}

// ---------- Upload Area (New Project) ----------
function formatBytes(bytes) {
  const b = Number(bytes) || 0;
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 ** 3) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  return `${(b / (1024 ** 3)).toFixed(2)} GB`;
}

function getFileExtension(name) {
  const idx = String(name || '').lastIndexOf('.');
  return idx >= 0 ? String(name).slice(idx).toLowerCase() : '';
}

function probeSelectedFileDuration(file, isVideo) {
  return new Promise((resolve) => {
    try {
      const objUrl = URL.createObjectURL(file);
      const el = document.createElement(isVideo ? 'video' : 'audio');
      el.preload = 'metadata';
      const cleanup = (dur) => {
        URL.revokeObjectURL(objUrl);
        resolve(dur);
      };
      el.onloadedmetadata = () => cleanup(Number.isFinite(el.duration) ? el.duration : null);
      el.onerror = () => cleanup(null);
      el.src = objUrl;
    } catch (_) {
      resolve(null);
    }
  });
}

function clearSelectedFile({ clearError = true, preserveAutoName = false } = {}) {
  fileSelectionSeq += 1;
  selectedFile = null;
  selectedFileValid = false;
  selectedFileDurationSec = null;
  $('fileInput').value = '';
  $('fileLabel').textContent = '';
  $('selectedFileMeta').textContent = '—';
  if (!preserveAutoName && projectNameAutoFilled) {
    $('projectName').value = '';
    projectNameAutoFilled = false;
  }
  $('dropzoneEmpty').classList.remove('hidden');
  $('fileSelectedCard').classList.add('hidden');
  $('progressFilename').textContent = '—';
  $('progressDuration').textContent = '—';
  setProgress(0, 'Preparing subtitles', 'Reading media file…');
  if (clearError) $('errorBox').classList.add('hidden');
  updateCreateSummary();
  updateGenerateButtonState();
}

async function cancelActiveJobIfRunning() {
  activeSubmissionSeq += 1;
  if (pollHandle) {
    clearInterval(pollHandle);
    pollHandle = null;
  }
  const activeJobId = currentJob;
  const wasRunning = jobInFlight;
  currentJob = null;
  jobInFlight = false;
  if (activeJobId && wasRunning) {
    try {
      await apiClient.postJson(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, {});
    } catch (_) { }
  }
}

async function resetNewProjectForm({ resetConfig = true, cancelRunning = true, clearError = true } = {}) {
  if (cancelRunning) {
    await cancelActiveJobIfRunning();
  } else {
    if (pollHandle) {
      clearInterval(pollHandle);
      pollHandle = null;
    }
    currentJob = null;
    jobInFlight = false;
  }
  clearSelectedFile({ clearError, preserveAutoName: false });
  $('projectName').value = '';
  projectNameAutoFilled = false;
  if (resetConfig) {
    $('language').value = 'auto';
    $('maxWords').value = uiPrefs.maxWords || '4';
    if ($('audioEnhancement').querySelector(`option[value="${backendDefaults.audio_enhancement || 'auto'}"]`)) {
      $('audioEnhancement').value = backendDefaults.audio_enhancement || 'auto';
    } else {
      $('audioEnhancement').value = 'auto';
    }
    populateScriptSelect($('scriptMode'), 'auto');
  }
  updateCreateSummary();
  updateGenerateButtonState();
}

async function startNewTranscription({ resetConfig = false } = {}) {
  await flushPendingSave();
  releaseMediaHandles();
  currentProjectId = null;
  currentProjectName = '';
  currentProjectLanguage = 'auto';
  currentProjectDetectedLanguage = '';
  currentDurationSec = 0;
  hasUnsavedChanges = false;
  latestSaveSeq = 0;
  undoStack = [];
  redoStack = [];
  selectedWordLoc = null;
  waveformPeaks = [];
  segments = [];
  lastActiveCueIdx = -1;
  updateUndoButtons();
  if ($('wordInspector')) $('wordInspector').classList.add('hidden');
  if ($('liveCaption')) $('liveCaption').textContent = '—';
  if ($('previewTimeReadout')) $('previewTimeReadout').textContent = '00:00.0 / 00:00.0';
  await resetNewProjectForm({ resetConfig, cancelRunning: true, clearError: true });
  history.replaceState(null, '', '#workspace');
  setActiveNav('new');
}

async function setFile(file) {
  if (!file) return;
  if (jobInFlight || pollHandle) {
    await cancelActiveJobIfRunning();
  }
  const ext = getFileExtension(file.name);
  if (!SUPPORTED_EXTS.has(ext)) {
    clearSelectedFile({ clearError: false });
    showError(`Unsupported file format (${ext || 'unknown'}). Upload MP4, MOV, MKV, WEBM, AVI, MP3, WAV, M4A, AAC, FLAC, or OGG.`, false);
    return;
  }

  const seq = ++fileSelectionSeq;
  currentJob = null;
  jobInFlight = false;
  $('errorBox').classList.add('hidden');
  $('progressFilename').textContent = file.name;
  $('progressDuration').textContent = 'Measuring…';
  setProgress(0, 'Preparing subtitles', 'Reading media file…');

  selectedFile = file;
  selectedFileValid = true;
  selectedFileDurationSec = null;
  const isVideo = VIDEO_EXTS.has(ext);
  $('fileLabel').textContent = file.name;
  $('selectedFileMeta').textContent = formatBytes(file.size);
  $('selectedMediaIcon').innerHTML = isVideo
    ? '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>'
    : '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>';

  $('dropzoneEmpty').classList.add('hidden');
  $('fileSelectedCard').classList.remove('hidden');

  if (!$('projectName').value.trim() || projectNameAutoFilled) {
    $('projectName').value = file.name.replace(/\.[^/.]+$/, '');
    projectNameAutoFilled = true;
  }
  updateCreateSummary();
  updateGenerateButtonState();

  const dur = await probeSelectedFileDuration(file, isVideo);
  if (seq === fileSelectionSeq && selectedFile === file && dur !== null && dur > 0) {
    selectedFileDurationSec = dur;
    $('selectedFileMeta').textContent = `${formatBytes(file.size)} · ${formatDuration(dur)}`;
    updateCreateSummary();
  }
}

$('dropzone').addEventListener('click', (e) => {
  if (e.target.closest('#replaceMediaBtn') || e.target.closest('#removeMediaBtn')) return;
  if (!selectedFile) {
    $('fileInput').value = '';
    $('fileInput').click();
  }
});
$('dropzone').addEventListener('keydown', (e) => {
  if ((e.key === 'Enter' || e.key === ' ') && e.target === $('dropzone')) {
    e.preventDefault();
    $('fileInput').value = '';
    $('fileInput').click();
  }
});
$('fileInput').addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) setFile(e.target.files[0]);
});
$('replaceMediaBtn').addEventListener('click', async (e) => {
  e.stopPropagation();
  if (jobInFlight || pollHandle) {
    await cancelActiveJobIfRunning();
  }
  $('fileInput').value = '';
  $('fileInput').click();
});
$('removeMediaBtn').addEventListener('click', async (e) => {
  e.stopPropagation();
  await cancelActiveJobIfRunning();
  clearSelectedFile();
});
$('projectName').addEventListener('input', () => {
  projectNameAutoFilled = false;
  updateNewProjectActionStates();
});

const dz = $('dropzone');
['dragenter', 'dragover'].forEach((evt) => dz.addEventListener(evt, (e) => { e.preventDefault(); dz.classList.add('drag'); }));
['dragleave', 'drop'].forEach((evt) => dz.addEventListener(evt, (e) => { e.preventDefault(); dz.classList.remove('drag'); }));
dz.addEventListener('drop', (e) => {
  if (e.dataTransfer.files && e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});

$('language').addEventListener('change', () => {
  populateScriptSelect($('scriptMode'), $('language').value);
  updateNewProjectActionStates();
});
$('scriptMode').addEventListener('change', () => {
  updateScriptModeHint();
  updateCreateSummary();
  updateNewProjectActionStates();
});
$('maxWords').addEventListener('change', () => {
  updateCreateSummary();
  updateNewProjectActionStates();
});
$('audioEnhancement').addEventListener('change', () => {
  updateCreateSummary();
  updateNewProjectActionStates();
});

// ---------- Auto-Save, Undo & Redo ----------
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
  if (state === 'saving') {
    el.classList.add('saving');
    el.querySelector('svg').innerHTML = '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>';
  } else if (state === 'error') {
    el.classList.add('error');
    el.querySelector('svg').innerHTML = '<circle cx="12" cy="12" r="9"/><path d="M15 9l-6 6M9 9l6 6"/>';
  } else {
    el.querySelector('svg').innerHTML = '<polyline points="20 6 9 17 4 12"/>';
  }
  $('saveStatusText').textContent = label;
}

function buildSavePayload() {
  const effLang = ($('language').value && $('language').value !== 'auto')
    ? $('language').value
    : (currentProjectDetectedLanguage || currentProjectLanguage || $('language').value);
  return {
    segments: segments.map((s, idx) => ({
      index: idx + 1,
      start: Number(s.start) || 0,
      end: Number(s.end) || 0,
      text: String(s.text ?? ''),
      ...(Array.isArray(s.words) ? { words: s.words } : {}),
    })),
    requested_language: currentProjectLanguage || $('language').value,
    language: effLang,
    script_mode: $('liveScriptMode').value,
    source_candidate: $('liveCandidate').value,
    max_words_per_line: Number($('liveMaxWords').value) || 4,
    settings: {
      audio_enhancement: $('audioEnhancement').value,
      enable_punctuation: backendDefaults.enable_punctuation,
      enable_forced_alignment: backendDefaults.enable_forced_alignment,
    },
  };
}

function scheduleAutoSave(delayMs = 600) {
  if (!currentProjectId) return;
  hasUnsavedChanges = true;
  latestSaveSeq += 1;
  setSaveState('saving', 'Saving…');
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
  setSaveState('saving', 'Saving…');
  try {
    const data = await apiClient.postJson(`/api/projects/${encodeURIComponent(targetId)}/save`, buildSavePayload());
    if (currentProjectId === targetId) {
      $('compareFinalText').textContent = data.final_transcript_text || segments.map((s) => s.text).join(' ').trim();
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
      showError(`Could not save changes: ${err.message}`, false);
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

// ---------- Recent Projects ----------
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

function getSortedFilteredProjects(projects, query) {
  const q = String(query || '').trim().toLowerCase();
  const filtered = q
    ? projects.filter((p) => {
      const hay = [
        p.name,
        p.original_filename,
        formatLanguageLabel(p.requested_language || p.language),
        formatScriptModeLabel(p.script_mode),
      ].join(' ').toLowerCase();
      return hay.includes(q);
    })
    : [...projects];

  const sortMode = $('projectSort') ? $('projectSort').value : 'updated_desc';
  filtered.sort((a, b) => {
    if (sortMode === 'name_asc') {
      return String(a.name || '').localeCompare(String(b.name || ''));
    }
    if (sortMode === 'duration_desc') {
      return Number(b.duration || 0) - Number(a.duration || 0);
    }
    const ta = new Date(a.updated_at || a.last_opened_at || 0).getTime();
    const tb = new Date(b.updated_at || b.last_opened_at || 0).getTime();
    return sortMode === 'updated_asc' ? ta - tb : tb - ta;
  });
  return filtered;
}

function applyProjectsViewMode(mode, persist = true) {
  const clean = mode === 'grid' ? 'grid' : 'list';
  if (persist) saveUiPrefs({ projectsView: clean });
  if ($('viewListBtn')) {
    $('viewListBtn').classList.toggle('active', clean === 'list');
    $('viewListBtn').setAttribute('aria-pressed', clean === 'list' ? 'true' : 'false');
  }
  if ($('viewGridBtn')) {
    $('viewGridBtn').classList.toggle('active', clean === 'grid');
    $('viewGridBtn').setAttribute('aria-pressed', clean === 'grid' ? 'true' : 'false');
  }
  renderProjectsTable(allProjectsCache, $('projectSearch').value, []);
}

$('viewListBtn').addEventListener('click', () => applyProjectsViewMode('list'));
$('viewGridBtn').addEventListener('click', () => applyProjectsViewMode('grid'));
$('projectSort').addEventListener('change', () => renderProjectsTable(allProjectsCache, $('projectSearch').value, []));

let searchTimer = null;
$('projectSearch').addEventListener('input', () => {
  if (searchTimer) clearTimeout(searchTimer);
  searchTimer = setTimeout(() => renderProjectsTable(allProjectsCache, $('projectSearch').value, []), 120);
});

async function loadProjects(query = '') {
  if (apiClient.isHostedOrigin && !apiClient.connected) {
    allProjectsCache = [];
    renderProjectsTable([], query.trim(), [{ folder: 'Connection', issue: 'Connect to this computer to view saved local projects.' }]);
    return;
  }
  try {
    const data = await apiClient.getJson('/api/projects');
    allProjectsCache = data.projects || [];
    renderProjectsTable(allProjectsCache, query.trim(), data.warnings || []);
  } catch (err) {
    showError(err.message, false);
  }
}

function createMediaIconBox(isVid) {
  const box = document.createElement('span');
  box.className = 'proj-media-icon';
  box.innerHTML = isVid
    ? '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>'
    : '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>';
  return box;
}

function buildMediaThumb(p) {
  const wrap = document.createElement('div');
  wrap.className = 'proj-cell';

  if (p.is_video && !p.media_missing && !p.folder_missing) {
    const img = document.createElement('img');
    img.className = 'proj-thumb';
    img.alt = '';
    img.loading = 'lazy';
    img.src = apiClient.url(`/api/projects/${encodeURIComponent(p.id)}/thumbnail`);
    img.onerror = () => img.replaceWith(createMediaIconBox(true));
    wrap.appendChild(img);
  } else {
    wrap.appendChild(createMediaIconBox(Boolean(p.is_video)));
  }

  const textWrap = document.createElement('div');
  const nameEl = document.createElement('span');
  nameEl.className = 'proj-name';
  nameEl.textContent = p.name;
  const subEl = document.createElement('span');
  subEl.className = 'proj-sub';
  subEl.textContent = `${p.cue_count || 0} cues`;
  textWrap.appendChild(nameEl);
  textWrap.appendChild(subEl);
  wrap.appendChild(textWrap);
  return wrap;
}

function buildProjectActionControls(p) {
  const actWrap = document.createElement('div');
  actWrap.className = 'proj-actions';

  const openBtn = document.createElement('button');
  openBtn.type = 'button';
  openBtn.className = 'btn secondary small';
  openBtn.textContent = 'Open';
  openBtn.addEventListener('click', () => openProject(p.id, true, true));

  const moreBtn = document.createElement('button');
  moreBtn.type = 'button';
  moreBtn.className = 'icon-btn';
  moreBtn.title = 'Project actions';
  moreBtn.setAttribute('aria-label', `Actions for ${p.name}`);
  moreBtn.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><circle cx="12" cy="5" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="12" cy="19" r="1.6"/></svg>';

  const menu = document.createElement('div');
  menu.className = 'menu-popover hidden';
  menu.setAttribute('role', 'menu');

  const mOpen = document.createElement('button');
  mOpen.type = 'button';
  mOpen.className = 'menu-item';
  mOpen.textContent = 'Open / Edit';
  mOpen.addEventListener('click', () => { closeOpenRowMenus(); openProject(p.id, true, true); });

  const mRen = document.createElement('button');
  mRen.type = 'button';
  mRen.className = 'menu-item';
  mRen.textContent = 'Rename';
  mRen.addEventListener('click', () => { closeOpenRowMenus(); openRenameDialog(p.id, p.name); });

  const mDel = document.createElement('button');
  mDel.type = 'button';
  mDel.className = 'menu-item danger';
  mDel.textContent = 'Delete';
  mDel.addEventListener('click', () => { closeOpenRowMenus(); openDeleteDialog(p.id, p.name); });

  menu.appendChild(mOpen);
  menu.appendChild(mRen);
  menu.appendChild(mDel);

  moreBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const wasOpen = !menu.classList.contains('hidden');
    closeOpenRowMenus();
    if (!wasOpen) {
      menu.classList.remove('hidden');
      openRowMenuEl = menu;
    }
  });

  actWrap.appendChild(openBtn);
  actWrap.appendChild(moreBtn);
  actWrap.appendChild(menu);
  return actWrap;
}

function getProjectStatusLabel(p) {
  if (p.folder_missing) return { label: 'Missing folder', warn: true };
  if (p.media_missing) return { label: 'Missing media', warn: true };
  if (p.metadata_corrupted) return { label: 'Needs check', warn: true };
  if (p.status === 'saved' || p.status === 'completed') return { label: 'Saved', warn: false };
  if (p.status === 'error') return { label: 'Needs retry', warn: true };
  if (p.status === 'cancelled') return { label: 'Cancelled', warn: true };
  return { label: p.status || 'Saved', warn: false };
}

function renderProjectsTable(projects, query, warnings) {
  const warnEl = $('projectsWarning');
  if (warnings && warnings.length) {
    warnEl.textContent = warnings.map((w) => `${w.folder}: ${w.issue}`).join(' · ');
    warnEl.classList.remove('hidden');
  } else {
    warnEl.classList.add('hidden');
  }

  const emptyEl = $('projectsEmpty');
  const wrapEl = $('projectsTableWrap');
  const gridEl = $('projectsGridWrap');
  const body = $('projectsBody');
  body.innerHTML = '';
  gridEl.innerHTML = '';

  const list = getSortedFilteredProjects(projects, query);

  if (!list.length) {
    wrapEl.classList.add('hidden');
    gridEl.classList.add('hidden');
    emptyEl.classList.remove('hidden');
    const titleEl = emptyEl.querySelector('strong');
    const descEl = emptyEl.querySelector('p');
    if (String(query || '').trim()) {
      titleEl.textContent = 'No matching projects';
      descEl.textContent = `No projects matched "${query.trim()}".`;
    } else {
      titleEl.textContent = 'No projects yet';
      descEl.textContent = 'Create your first subtitle project to get started.';
    }
    return;
  }

  emptyEl.classList.add('hidden');
  const isGrid = uiPrefs.projectsView === 'grid';
  wrapEl.classList.toggle('hidden', isGrid);
  gridEl.classList.toggle('hidden', !isGrid);

  list.forEach((p) => {
    const langDisplay = formatLanguageLabel(
      p.requested_language && p.requested_language !== 'auto'
        ? p.requested_language
        : (p.language || p.requested_language)
    );
    const formatDisplay = formatScriptModeLabel(p.script_mode);
    const statusInfo = getProjectStatusLabel(p);

    if (!isGrid) {
      const tr = document.createElement('tr');

      const tdName = document.createElement('td');
      tdName.appendChild(buildMediaThumb(p));
      tr.appendChild(tdName);

      const tdFile = document.createElement('td');
      tdFile.textContent = p.original_filename || '—';
      tr.appendChild(tdFile);

      const tdLang = document.createElement('td');
      tdLang.textContent = langDisplay;
      tr.appendChild(tdLang);

      const tdFmt = document.createElement('td');
      const fmtPill = document.createElement('span');
      fmtPill.className = 'format-pill';
      fmtPill.textContent = formatDisplay;
      tdFmt.appendChild(fmtPill);
      tr.appendChild(tdFmt);

      const tdDur = document.createElement('td');
      tdDur.textContent = formatDuration(p.duration);
      tr.appendChild(tdDur);

      const tdMod = document.createElement('td');
      tdMod.textContent = formatIsoDate(p.updated_at);
      tr.appendChild(tdMod);

      const tdStatus = document.createElement('td');
      const st = document.createElement('span');
      st.className = `status-tag${statusInfo.warn ? ' warn' : ''}`;
      st.textContent = statusInfo.label;
      tdStatus.appendChild(st);
      tr.appendChild(tdStatus);

      const tdAct = document.createElement('td');
      tdAct.className = 'col-actions';
      tdAct.appendChild(buildProjectActionControls(p));
      tr.appendChild(tdAct);

      body.appendChild(tr);
    } else {
      const card = document.createElement('article');
      card.className = 'proj-card';

      const mediaBox = document.createElement('div');
      mediaBox.className = 'proj-card-media';
      if (p.is_video && !p.media_missing && !p.folder_missing) {
        const img = document.createElement('img');
        img.alt = '';
        img.loading = 'lazy';
        img.src = apiClient.url(`/api/projects/${encodeURIComponent(p.id)}/thumbnail`);
        img.onerror = () => img.replaceWith(createMediaIconBox(true));
        mediaBox.appendChild(img);
      } else {
        mediaBox.innerHTML = p.is_video
          ? '<svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" stroke-width="1.6"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>'
          : '<svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>';
      }
      const durBadge = document.createElement('span');
      durBadge.className = 'proj-card-dur';
      durBadge.textContent = formatDuration(p.duration);
      mediaBox.appendChild(durBadge);
      card.appendChild(mediaBox);

      const cardBody = document.createElement('div');
      cardBody.className = 'proj-card-body';

      const title = document.createElement('div');
      title.className = 'proj-card-title';
      title.textContent = p.name;

      const fname = document.createElement('div');
      fname.className = 'proj-card-file';
      fname.textContent = p.original_filename || '—';

      const meta = document.createElement('div');
      meta.className = 'proj-card-meta';
      const lPill = document.createElement('span');
      lPill.className = 'format-pill';
      lPill.textContent = langDisplay;
      const fPill = document.createElement('span');
      fPill.className = 'format-pill';
      fPill.textContent = formatDisplay;
      const st = document.createElement('span');
      st.className = `status-tag${statusInfo.warn ? ' warn' : ''}`;
      st.textContent = statusInfo.label;
      meta.appendChild(lPill);
      meta.appendChild(fPill);
      meta.appendChild(st);

      const foot = document.createElement('div');
      foot.className = 'proj-card-foot';
      const dt = document.createElement('span');
      dt.className = 'proj-card-date';
      dt.textContent = formatIsoDate(p.updated_at);
      foot.appendChild(dt);
      foot.appendChild(buildProjectActionControls(p));

      cardBody.appendChild(title);
      cardBody.appendChild(fname);
      cardBody.appendChild(meta);
      cardBody.appendChild(foot);
      card.appendChild(cardBody);
      gridEl.appendChild(card);
    }
  });
}

// ---------- Rename & Delete Modals ----------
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

async function commitProjectRename(targetId, newName) {
  const data = await apiClient.patchJson(`/api/projects/${encodeURIComponent(targetId)}`, { name: newName });
  if (currentProjectId === targetId) {
    currentProjectName = data.name;
    $('editorProjectTitleInput').value = data.name;
  }
  return data;
}

$('renameConfirmBtn').addEventListener('click', async () => {
  const newName = $('renameInput').value.trim();
  if (!pendingRenameId || !newName) return;
  try {
    await commitProjectRename(pendingRenameId, newName);
    pendingRenameId = null;
    $('renameModal').classList.add('hidden');
    await loadProjects($('projectSearch').value);
  } catch (err) {
    showError(err.message, false);
  }
});

$('editorProjectTitleInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    $('editorProjectTitleInput').blur();
  }
});

$('editorProjectTitleInput').addEventListener('blur', async () => {
  if (!currentProjectId) return;
  const nextName = $('editorProjectTitleInput').value.trim();
  if (!nextName) {
    $('editorProjectTitleInput').value = currentProjectName;
    return;
  }
  if (nextName === currentProjectName) return;
  try {
    await commitProjectRename(currentProjectId, nextName);
  } catch (err) {
    $('editorProjectTitleInput').value = currentProjectName;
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

// ---------- Open Existing Project ----------
function releaseMediaHandles() {
  ['videoPlayer', 'audioPlayer'].forEach((id) => {
    const el = $(id);
    try { el.pause(); } catch (_) { }
    if (el.src) {
      el.removeAttribute('src');
      try { el.load(); } catch (_) { }
    }
    el.classList.add('hidden');
  });
  $('audioPlaceholder').classList.add('hidden');
  $('mediaPreviewWrap').classList.remove('is-audio');
}

async function loadWaveform(projectId) {
  waveformPeaks = [];
  if (!projectId) return;
  try {
    const data = await apiClient.getJson(`/api/projects/${encodeURIComponent(projectId)}/waveform?buckets=260`);
    waveformPeaks = Array.isArray(data.peaks) ? data.peaks : [];
    if (data.duration) currentDurationSec = Number(data.duration);
    drawTimeline();
  } catch (_) { }
}

async function openProject(projectId, touch = true, updateHash = true) {
  await flushPendingSave();
  $('errorBox').classList.add('hidden');
  try {
    const proj = await apiClient.getJson(`/api/projects/${encodeURIComponent(projectId)}?touch=${touch ? 'true' : 'false'}`);
    currentProjectId = proj.id;
    currentProjectName = proj.name;
    currentProjectLanguage = proj.requested_language || proj.language || 'auto';
    currentProjectDetectedLanguage = proj.language || '';
    currentDurationSec = Number(proj.duration || 0);
    currentJob = proj.last_job_id || null;
    hasUnsavedChanges = false;
    latestSaveSeq = 0;
    undoStack = [];
    redoStack = [];
    selectedWordLoc = null;
    lastActiveCueIdx = -1;
    updateUndoButtons();
    $('wordInspector').classList.add('hidden');

    if (updateHash) history.replaceState(null, '', `#project=${proj.id}`);

    if (proj.status === 'processing' || proj.status === 'queued') {
      $('progressFilename').textContent = proj.original_filename || proj.name || '—';
      $('progressDuration').textContent = formatDuration(proj.duration);
      $('cancelJobBtn').disabled = false;
      setActiveNav('progress');
      if (currentJob) {
        if (pollHandle) clearInterval(pollHandle);
        pollHandle = setInterval(checkJob, 900);
        checkJob();
      } else {
        setProgress(15, 'Preparing subtitles', 'Processing your media file…');
      }
      return;
    }

    const pSettings = proj.settings || {};
    const orig = proj.original_transcript || {};
    const reqLang = proj.requested_language && proj.requested_language !== 'auto'
      ? proj.requested_language
      : (proj.language || 'auto');
    const scriptMode = proj.script_mode || orig.script_mode || 'marathi_native';
    const maxWords = String(proj.max_words_per_line || orig.max_words_per_line || 4);
    const candidate = proj.source_candidate || orig.source_candidate || 'merged';

    populateScriptSelect($('liveScriptMode'), reqLang, scriptMode);
    $('liveMaxWords').value = maxWords;
    if ($('liveCandidate').querySelector(`option[value="${candidate}"]`)) $('liveCandidate').value = candidate;

    const warnBanner = $('projectWarningBanner');
    if (proj.warnings && proj.warnings.length) {
      warnBanner.textContent = proj.warnings.join(' ');
      warnBanner.classList.remove('hidden');
    } else {
      warnBanner.classList.add('hidden');
    }

    if (proj.status === 'error' && !(proj.segments && proj.segments.length)) {
      showError(proj.error_message || 'Previous subtitle generation failed for this project.', false);
    }

    segments = proj.segments || [];
    ensureCueWords();
    refreshFindMatches();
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
    drawTimeline();
  } catch (err) {
    showError(err.message, false);
    if (!$('projectsView').classList.contains('hidden')) return;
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
        source: 'user_edited',
        is_estimated: true,
      }));
    }
  });
}

// ---------- Transcription Job Submission & Clean Processing Screen ----------
function formatFriendlyProgressMessage(rawMsg, pct) {
  const m = String(rawMsg || '').toLowerCase();
  if (m.includes('extract') || m.includes('upload') || m.includes('queued') || pct < 12) return 'Preparing audio…';
  if (m.includes('detect')) return 'Detecting spoken language…';
  if (m.includes('align') || m.includes('forced')) return 'Syncing word timings…';
  if (m.includes('punctuat') || m.includes('syntactic') || m.includes('segment') || pct >= 85) return 'Formatting subtitle cues…';
  if (pct >= 98) return 'Finalizing subtitles…';
  return 'Transcribing speech…';
}

function setProgress(value, title, message) {
  const pct = Math.max(0, Math.min(100, Number(value) || 0));
  $('progressBar').style.width = `${pct}%`;
  $('progressPercent').textContent = `${pct}%`;
  $('progressTitle').textContent = title;
  $('progressMessage').textContent = message;
}

$('cancelJobBtn').addEventListener('click', async () => {
  $('cancelJobBtn').disabled = true;
  const cancelPromise = cancelActiveJobIfRunning();
  setProgress(0, 'Preparing subtitles', 'Reading media file…');
  history.replaceState(null, '', '#workspace');
  setActiveNav('new');
  updateGenerateButtonState();
  await cancelPromise;
});

$('generateBtn').addEventListener('click', async () => {
  if (!selectedFile || !selectedFileValid || jobInFlight) return;
  if (apiClient.isHostedOrigin && !apiClient.connected) {
    showError('Connect to this computer before generating subtitles.', false);
    return;
  }
  await flushPendingSave();
  releaseMediaHandles();
  const subSeq = ++activeSubmissionSeq;
  jobInFlight = true;
  $('generateBtn').disabled = true;
  $('errorBox').classList.add('hidden');
  $('progressFilename').textContent = selectedFile.name;
  $('progressDuration').textContent = selectedFileDurationSec ? formatDuration(selectedFileDurationSec) : 'Measuring…';
  $('cancelJobBtn').disabled = false;
  setActiveNav('progress');
  setProgress(2, 'Creating project', 'Preparing media file…');

  const fileForUpload = selectedFile;
  const form = new FormData();
  form.append('file', fileForUpload);
  form.append('project_name', $('projectName').value.trim());
  form.append('language', $('language').value);
  form.append('engine', backendDefaults.engine);
  form.append('performance_profile', ($('prefPerfProfile') ? $('prefPerfProfile').value : '') || backendDefaults.performance_profile || 'best_quality');
  form.append('compare_models', backendDefaults.engine === 'compare' ? 'true' : 'false');
  form.append('script_mode', $('scriptMode').value);
  form.append('audio_enhancement', $('audioEnhancement').value);
  form.append('max_words_per_line', $('maxWords').value);
  form.append('compute_type', backendDefaults.compute_type);
  form.append('beam_size', String(backendDefaults.beam_size));
  form.append('vad_filter', backendDefaults.vad_filter ? 'true' : 'false');
  form.append('enable_punctuation', backendDefaults.enable_punctuation ? 'true' : 'false');
  form.append('enable_forced_alignment', backendDefaults.enable_forced_alignment ? 'true' : 'false');

  try {
    const data = await apiClient.postForm('/api/transcribe', form);
    if (subSeq !== activeSubmissionSeq) {
      if (data?.job_id) {
        apiClient.postJson(`/api/jobs/${encodeURIComponent(data.job_id)}/cancel`, {}).catch(() => { });
      }
      return;
    }
    currentJob = data.job_id;
    currentProjectId = data.project_id || null;
    currentProjectName = data.project_name || $('projectName').value.trim();
    if (currentProjectId) history.replaceState(null, '', `#project=${currentProjectId}`);
    if (pollHandle) clearInterval(pollHandle);
    pollHandle = setInterval(checkJob, 900);
    checkJob();
  } catch (err) {
    if (subSeq !== activeSubmissionSeq) return;
    jobInFlight = false;
    currentJob = null;
    showError(err.message, false);
    setActiveNav('new');
    updateGenerateButtonState();
  }
});

async function checkJob() {
  if (!currentJob) return;
  const capturedJobId = currentJob;
  const capturedSeq = activeSubmissionSeq;
  try {
    const job = await apiClient.getJson(`/api/jobs/${encodeURIComponent(capturedJobId)}`);
    if (!currentJob || currentJob !== capturedJobId || activeSubmissionSeq !== capturedSeq) return;
    const friendly = formatFriendlyProgressMessage(job.message, job.progress || 0);
    if (job.message) recordDeveloperLog(`Job ${currentJob}: [${job.progress || 0}%] ${job.message}`);
    if (job.filename) $('progressFilename').textContent = job.filename;
    setProgress(
      job.progress || 0,
      job.status === 'completed' ? 'Subtitles ready' : 'Creating subtitles',
      job.status === 'completed' ? 'Opening editor…' : friendly
    );
    if (job.status === 'completed') {
      clearInterval(pollHandle);
      pollHandle = null;
      jobInFlight = false;
      currentJob = null;
      clearSelectedFile({ clearError: true, preserveAutoName: false });
      $('projectName').value = '';
      projectNameAutoFilled = false;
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
    } else if (job.status === 'cancelled') {
      clearInterval(pollHandle);
      pollHandle = null;
      jobInFlight = false;
      currentJob = null;
      setProgress(0, 'Preparing subtitles', 'Reading media file…');
      setActiveNav('new');
      updateGenerateButtonState();
    } else if (job.status === 'error') {
      clearInterval(pollHandle);
      pollHandle = null;
      jobInFlight = false;
      currentJob = null;
      setProgress(0, 'Preparing subtitles', 'Reading media file…');
      showError(job.message || 'Subtitle generation failed.', false);
      setActiveNav('new');
      updateGenerateButtonState();
    }
  } catch (err) {
    if (!currentJob || currentJob !== capturedJobId || activeSubmissionSeq !== capturedSeq) return;
    clearInterval(pollHandle);
    pollHandle = null;
    jobInFlight = false;
    currentJob = null;
    showError(err.message, false);
    setActiveNav('new');
    updateGenerateButtonState();
  }
}

// ---------- Media Preview & Synchronized Highlighting ----------
function getActiveMedia() {
  const vid = $('videoPlayer');
  const aud = $('audioPlayer');
  return !vid.classList.contains('hidden') ? vid : aud;
}

function formatShortTime(sec) {
  const total = Math.max(0, Number(sec) || 0);
  const m = Math.floor(total / 60);
  const s = Math.floor(total % 60);
  const tenths = Math.floor((total % 1) * 10);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${tenths}`;
}

function updatePlayButtonLabels(playing) {
  const txt = playing ? 'Pause' : 'Play';
  $('previewPlayBtn').textContent = txt;
  $('timelinePlayBtn').textContent = txt;
  $('previewStateLabel').textContent = playing ? 'Playing' : 'Paused';
}

function togglePreviewPlay() {
  const active = getActiveMedia();
  if (!active || !active.src) return;
  if (active.paused) {
    active.play().catch(() => { });
  } else {
    active.pause();
  }
}

$('previewPlayBtn').addEventListener('click', togglePreviewPlay);
$('timelinePlayBtn').addEventListener('click', togglePreviewPlay);

function setupMediaPlayer(mediaInfo) {
  const vid = $('videoPlayer');
  const aud = $('audioPlayer');
  vid.classList.add('hidden');
  aud.classList.add('hidden');
  $('audioPlaceholder').classList.add('hidden');

  const mediaUrl = apiClient.url(mediaInfo.mediaUrl || `/api/media/${mediaInfo.id}`);
  const activePlayer = mediaInfo.is_video ? vid : aud;
  if (apiClient.isHostedOrigin) {
    activePlayer.crossOrigin = 'anonymous';
  } else {
    activePlayer.removeAttribute('crossorigin');
  }
  activePlayer.src = mediaUrl;
  activePlayer.classList.remove('hidden');
  $('mediaPreviewWrap').classList.toggle('is-audio', !mediaInfo.is_video);
  if (!mediaInfo.is_video) $('audioPlaceholder').classList.remove('hidden');

  activePlayer.onplay = () => updatePlayButtonLabels(true);
  activePlayer.onpause = () => updatePlayButtonLabels(false);
  activePlayer.onended = () => updatePlayButtonLabels(false);

  activePlayer.onloadedmetadata = () => {
    if (Number.isFinite(activePlayer.duration) && activePlayer.duration > 0) {
      currentDurationSec = activePlayer.duration;
      $('previewTimeReadout').textContent = `${formatShortTime(activePlayer.currentTime)} / ${formatShortTime(currentDurationSec)}`;
      drawTimeline();
    }
  };

  activePlayer.ontimeupdate = () => {
    const t = activePlayer.currentTime || 0;
    $('previewTimeReadout').textContent = `${formatShortTime(t)} / ${formatShortTime(currentDurationSec || activePlayer.duration || 0)}`;
    $('timelineTimecode').textContent = timecode(t);

    const idx = segments.findIndex((s) => t >= s.start && t <= s.end);
    $('liveCaption').textContent = idx >= 0 ? segments[idx].text : '—';

    const rows = $('segmentsBody').querySelectorAll('tr');
    rows.forEach((tr, i) => tr.classList.toggle('active-cue', i === idx));

    if (idx >= 0 && idx !== lastActiveCueIdx && !activePlayer.paused) {
      lastActiveCueIdx = idx;
      const activeTag = document.activeElement?.tagName;
      if (activeTag !== 'INPUT' && activeTag !== 'TEXTAREA' && rows[idx]) {
        rows[idx].scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
    } else if (idx < 0) {
      lastActiveCueIdx = -1;
    }

    $('segmentsBody').querySelectorAll('.word-chip').forEach((chip) => {
      const ws = Number(chip.dataset.start);
      const we = Number(chip.dataset.end);
      chip.classList.toggle('active-word', t >= ws && t <= we);
    });
    drawTimeline();
  };
  updatePlayButtonLabels(false);
}

function seekPlayer(seconds, autoPlay = true) {
  const active = getActiveMedia();
  if (active && active.src) {
    active.currentTime = Math.max(0, Number(seconds) || 0);
    if (autoPlay) active.play().catch(() => { });
    $('timelineTimecode').textContent = timecode(active.currentTime);
    drawTimeline();
  }
}

// ---------- Waveform & Cue Timeline ----------
function drawTimeline() {
  const canvas = $('timelineCanvas');
  if (!canvas || $('editorPanel').classList.contains('hidden')) return;
  const scrollWrap = $('timelineScroll');
  const zoom = Number($('timelineZoom').value) || 1;
  const baseWidth = Math.max(500, scrollWrap.clientWidth || 860);
  const width = Math.round(baseWidth * zoom);
  if (canvas.width !== width) canvas.width = width;
  const height = canvas.height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);

  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  const dur = Math.max(currentDurationSec || 0.1, segments.length ? segments[segments.length - 1].end : 1);

  if (waveformPeaks.length) {
    ctx.fillStyle = isDark ? '#323746' : '#cfd4df';
    const barW = width / waveformPeaks.length;
    waveformPeaks.forEach((pk, idx) => {
      const barH = Math.max(2, pk * (height * 0.56));
      const x = idx * barW;
      const y = (height - barH) / 2;
      ctx.fillRect(x, y, Math.max(1, barW - 1), barH);
    });
  }

  const activeMedia = getActiveMedia();
  const playT = activeMedia && activeMedia.src ? (activeMedia.currentTime || 0) : 0;
  segments.forEach((seg, i) => {
    const x1 = (Number(seg.start) / dur) * width;
    const x2 = Math.max(x1 + 3, (Number(seg.end) / dur) * width);
    const active = playT >= seg.start && playT <= seg.end;
    ctx.fillStyle = active
      ? (isDark ? 'rgba(79, 131, 241, 0.34)' : 'rgba(37, 99, 235, 0.22)')
      : (isDark ? 'rgba(138, 148, 173, 0.16)' : 'rgba(100, 116, 139, 0.12)');
    ctx.fillRect(x1, 4, x2 - x1, height - 8);
    ctx.strokeStyle = active ? (isDark ? '#5b8def' : '#2563eb') : (isDark ? '#4a5062' : '#9aa3b4');
    ctx.strokeRect(x1, 4, x2 - x1, height - 8);
    if (x2 - x1 >= 24) {
      ctx.fillStyle = isDark ? '#c5cad6' : '#474c59';
      ctx.font = '10px sans-serif';
      ctx.fillText(String(i + 1), x1 + 4, 15);
    }
  });

  const px = Math.min(width - 1, Math.max(0, (playT / dur) * width));
  ctx.strokeStyle = isDark ? '#f2847d' : '#dc2626';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, 0);
  ctx.lineTo(px, height);
  ctx.stroke();
  ctx.lineWidth = 1;
}

$('timelineZoom').addEventListener('change', drawTimeline);
window.addEventListener('resize', drawTimeline);
$('timelineCanvas').addEventListener('click', (e) => {
  const rect = $('timelineCanvas').getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
  const dur = Math.max(currentDurationSec || 0.1, segments.length ? segments[segments.length - 1].end : 1);
  seekPlayer(ratio * dur, true);
});

// ---------- Timecode, Word Inspector & Cue Editing ----------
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

function round3(v) {
  return Math.round((Number(v) || 0) * 1000) / 1000;
}

function syncCueTextFromWords(cue) {
  cue.text = (cue.words || []).map((w) => String(w.text || '').trim()).filter(Boolean).join(' ').trim();
  if (cue.words && cue.words.length) {
    const validStarts = cue.words.map((w) => Number(w.start)).filter(Number.isFinite);
    const validEnds = cue.words.map((w) => Number(w.end)).filter(Number.isFinite);
    if (validStarts.length && validEnds.length) {
      cue.start = Math.min(...validStarts);
      cue.end = Math.max(cue.start + 0.05, Math.max(...validEnds));
    }
  }
}

function closeWordInspector() {
  selectedWordLoc = null;
  $('wordInspector').classList.add('hidden');
  renderSegments();
}

function selectWord(cueIdx, wordIdx) {
  const cue = segments[cueIdx];
  const w = cue && cue.words && cue.words[wordIdx];
  if (!w) return;
  selectedWordLoc = { cueIdx, wordIdx };
  $('wordInspector').classList.remove('hidden');
  $('selectedWordInput').value = w.text;
  $('selectedWordStartInput').value = Number(w.start).toFixed(2);
  $('selectedWordEndInput').value = Number(w.end).toFixed(2);
  $('moveWordPrevBtn').disabled = cueIdx === 0;
  $('moveWordNextBtn').disabled = cueIdx >= segments.length - 1;
  renderSegments();
  seekPlayer(w.start, false);
}

$('clearWordSelBtn').addEventListener('click', closeWordInspector);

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
    w.source = 'user_edited';
  } else {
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

function applySelectedWordTimestampEdit() {
  if (!selectedWordLoc) return;
  const cue = segments[selectedWordLoc.cueIdx];
  const w = cue?.words?.[selectedWordLoc.wordIdx];
  if (!w) return;
  const nextS = Math.max(0, round3($('selectedWordStartInput').value));
  const nextE = Math.max(nextS + 0.04, round3($('selectedWordEndInput').value));
  if (nextS === round3(w.start) && nextE === round3(w.end)) return;
  pushUndoSnapshot();
  w.start = nextS;
  w.end = nextE;
  w.source = 'user_edited';
  w.is_estimated = false;
  syncCueTextFromWords(cue);
  $('selectedWordStartInput').value = nextS.toFixed(2);
  $('selectedWordEndInput').value = nextE.toFixed(2);
  renderSegments();
  drawTimeline();
  scheduleAutoSave(400);
}

$('selectedWordStartInput').addEventListener('change', applySelectedWordTimestampEdit);
$('selectedWordEndInput').addEventListener('change', applySelectedWordTimestampEdit);

$('deleteWordBtn').addEventListener('click', () => {
  if (!selectedWordLoc) return;
  const { cueIdx, wordIdx } = selectedWordLoc;
  const cue = segments[cueIdx];
  if (!cue?.words?.[wordIdx]) return;
  pushUndoSnapshot();
  cue.words.splice(wordIdx, 1);
  if (!cue.words.length) {
    segments.splice(cueIdx, 1);
    closeWordInspector();
  } else {
    syncCueTextFromWords(cue);
    selectWord(cueIdx, Math.min(wordIdx, cue.words.length - 1));
  }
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
  selectWord(cueIdx - 1, segments[cueIdx - 1].words.length - 1);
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
  selectWord(targetCueIdx, 0);
  drawTimeline();
  scheduleAutoSave(300);
});

function resolveTargetCueIndex() {
  if (selectedWordLoc && selectedWordLoc.cueIdx < segments.length) return selectedWordLoc.cueIdx;
  const active = getActiveMedia();
  const playT = active && active.src ? (active.currentTime || 0) : 0;
  const atTime = segments.findIndex((s) => playT >= s.start && playT <= s.end);
  return atTime >= 0 ? atTime : 0;
}

function splitCueAt(cueIdx, forcedWordIdx = null) {
  const cue = segments[cueIdx];
  ensureCueWords();
  if (!cue || cue.words.length < 2) return;
  const active = getActiveMedia();
  const playT = active && active.src ? (active.currentTime || 0) : 0;

  let splitAt = forcedWordIdx !== null
    ? forcedWordIdx
    : (selectedWordLoc && selectedWordLoc.cueIdx === cueIdx && selectedWordLoc.wordIdx > 0
      ? selectedWordLoc.wordIdx
      : cue.words.findIndex((w) => w.start >= playT));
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
  closeWordInspector();
  drawTimeline();
  scheduleAutoSave(300);
}

$('splitCueBtn').addEventListener('click', () => {
  if (!segments.length) return;
  splitCueAt(resolveTargetCueIndex());
});

$('mergeCueBtn').addEventListener('click', () => {
  if (segments.length < 2) return;
  const idx = Math.min(resolveTargetCueIndex(), segments.length - 2);
  mergeWithNextCue(idx);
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
  segments.sort((a, b) => a.start - b.start);
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
});

$('undoBtn').addEventListener('click', () => {
  if (!undoStack.length) return;
  redoStack.push({ segments: cloneSegments(segments), selectedWordLoc: selectedWordLoc ? { ...selectedWordLoc } : null });
  const prev = undoStack.pop();
  segments = prev.segments;
  selectedWordLoc = prev.selectedWordLoc;
  updateUndoButtons();
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
});

$('redoBtn').addEventListener('click', () => {
  if (!redoStack.length) return;
  undoStack.push({ segments: cloneSegments(segments), selectedWordLoc: selectedWordLoc ? { ...selectedWordLoc } : null });
  const nxt = redoStack.pop();
  segments = nxt.segments;
  selectedWordLoc = nxt.selectedWordLoc;
  updateUndoButtons();
  renderSegments();
  drawTimeline();
  scheduleAutoSave(300);
});

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
  if ($('editorPanel').classList.contains('hidden')) return;
  const tag = document.activeElement?.tagName;
  const inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !inInput) {
    e.preventDefault();
    $('undoBtn').click();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y' && !inInput) {
    e.preventDefault();
    $('redoBtn').click();
  } else if (e.code === 'Space' && !inInput) {
    e.preventDefault();
    togglePreviewPlay();
  }
});

// Find & Replace
$('toggleFindBtn').addEventListener('click', () => {
  const bar = $('findReplaceBar');
  bar.classList.toggle('hidden');
  if (!bar.classList.contains('hidden')) $('findInput').focus();
});

function refreshFindMatches() {
  findQuery = ($('findInput').value || '').trim().toLowerCase();
  findMatches = [];
  if (findQuery) {
    segments.forEach((seg, ci) => {
      (seg.words || []).forEach((w, wi) => {
        if (String(w.text || '').toLowerCase().includes(findQuery)) {
          findMatches.push({ cueIdx: ci, wordIdx: wi });
        }
      });
    });
  }
  findCursor = findMatches.length ? 0 : -1;
  $('findCount').textContent = findQuery ? `${findMatches.length} match${findMatches.length === 1 ? '' : 'es'}` : '';
}

$('findInput').addEventListener('input', () => {
  refreshFindMatches();
  renderSegments();
});

$('findNextBtn').addEventListener('click', () => {
  if (!findMatches.length) return;
  const target = findMatches[findCursor % findMatches.length];
  findCursor = (findCursor + 1) % findMatches.length;
  selectWord(target.cueIdx, target.wordIdx);
});

function replaceWordTokenPreservingTiming(wordObj, regex, repl) {
  wordObj.text = wordObj.text.replace(regex, repl);
  wordObj.source = 'user_edited';
}

$('replaceOneBtn').addEventListener('click', () => {
  const q = ($('findInput').value || '').trim();
  const repl = $('replaceInput').value;
  if (!q) return;
  if (!findMatches.length) refreshFindMatches();
  if (!findMatches.length) return;
  const loc = selectedWordLoc && findMatches.some((m) => m.cueIdx === selectedWordLoc.cueIdx && m.wordIdx === selectedWordLoc.wordIdx)
    ? selectedWordLoc
    : findMatches[0];
  const cue = segments[loc.cueIdx];
  const w = cue?.words?.[loc.wordIdx];
  if (!w) return;
  pushUndoSnapshot();
  const rx = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i');
  replaceWordTokenPreservingTiming(w, rx, repl);
  syncCueTextFromWords(cue);
  refreshFindMatches();
  renderSegments();
  scheduleAutoSave(300);
});

$('replaceAllBtn').addEventListener('click', () => {
  const q = ($('findInput').value || '').trim();
  const repl = $('replaceInput').value;
  if (!q) return;
  refreshFindMatches();
  if (!findMatches.length) return;
  pushUndoSnapshot();
  const rx = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi');
  segments.forEach((cue) => {
    let touched = false;
    (cue.words || []).forEach((w) => {
      if (rx.test(w.text)) {
        rx.lastIndex = 0;
        replaceWordTokenPreservingTiming(w, rx, repl);
        touched = true;
      }
      rx.lastIndex = 0;
    });
    if (touched) syncCueTextFromWords(cue);
  });
  refreshFindMatches();
  renderSegments();
  scheduleAutoSave(300);
});

function mergeWithNextCue(index) {
  if (index < 0 || index >= segments.length - 1) return;
  pushUndoSnapshot();
  const a = segments[index];
  const b = segments[index + 1];
  const mergedWords = [...(a.words || []), ...(b.words || [])];
  a.end = b.end;
  a.words = mergedWords;
  syncCueTextFromWords(a);
  segments.splice(index + 1, 1);
  closeWordInspector();
  drawTimeline();
  scheduleAutoSave(300);
}

function updateCueWordsAfterLineEdit(seg, newText) {
  const newTokens = newText.trim().split(/\s+/).filter(Boolean);
  const oldWords = Array.isArray(seg.words) ? seg.words : [];
  if (!newTokens.length) {
    seg.text = '';
    seg.words = [];
    return;
  }
  const s = Number(seg.start) || 0;
  const e = Math.max(s + 0.05, Number(seg.end) || s + 0.5);
  if (newTokens.length === oldWords.length) {
    seg.words = oldWords.map((w, idx) => ({ ...w, text: newTokens[idx], source: 'user_edited' }));
  } else {
    seg.words = newTokens.map((tok, idx) => {
      const matched = oldWords[idx];
      return {
        start: matched ? Number(matched.start) : s,
        end: matched ? Number(matched.end) : e,
        text: tok,
        source: 'user_edited',
        is_estimated: !matched,
      };
    });
  }
  seg.text = newText.trim();
}

function renderSegments() {
  ensureCueWords();
  const tbody = $('segmentsBody');
  tbody.innerHTML = '';

  segments.forEach((seg, index) => {
    const tr = document.createElement('tr');

    const numTd = document.createElement('td');
    numTd.className = 'col-num';
    const numBtn = document.createElement('button');
    numBtn.type = 'button';
    numBtn.className = 'cue-num-btn';
    numBtn.textContent = index + 1;
    numBtn.title = `Seek preview to ${timecode(seg.start)}`;
    numBtn.addEventListener('click', () => seekPlayer(seg.start, true));

    const orderWrap = document.createElement('span');
    orderWrap.className = 'order-btns';

    const up = document.createElement('button');
    up.type = 'button';
    up.className = 'order-btn';
    up.textContent = '↑';
    up.title = 'Move cue up';
    up.disabled = index === 0;
    up.addEventListener('click', () => {
      if (index === 0) return;
      pushUndoSnapshot();
      [segments[index - 1], segments[index]] = [segments[index], segments[index - 1]];
      closeWordInspector();
      drawTimeline();
      scheduleAutoSave(400);
    });

    const dn = document.createElement('button');
    dn.type = 'button';
    dn.className = 'order-btn';
    dn.textContent = '↓';
    dn.title = 'Move cue down';
    dn.disabled = index === segments.length - 1;
    dn.addEventListener('click', () => {
      if (index >= segments.length - 1) return;
      pushUndoSnapshot();
      [segments[index + 1], segments[index]] = [segments[index], segments[index + 1]];
      closeWordInspector();
      drawTimeline();
      scheduleAutoSave(400);
    });

    orderWrap.appendChild(up);
    orderWrap.appendChild(dn);
    numTd.appendChild(numBtn);
    numTd.appendChild(orderWrap);

    const startTd = document.createElement('td');
    startTd.className = 'col-time';
    const startInput = document.createElement('input');
    startInput.type = 'text';
    startInput.className = 'time';
    startInput.value = timecode(seg.start);
    startInput.setAttribute('aria-label', `Cue ${index + 1} start`);
    startInput.addEventListener('change', () => {
      pushUndoSnapshot();
      const prevStart = Number(seg.start) || 0;
      const nextStart = parseTime(startInput.value);
      const delta = nextStart - prevStart;
      seg.start = nextStart;
      if (seg.end < seg.start + 0.05) seg.end = round3(seg.start + 0.25);
      (seg.words || []).forEach((w) => {
        w.start = Math.max(0, round3(Number(w.start) + delta));
        w.end = Math.max(w.start + 0.03, round3(Number(w.end) + delta));
      });
      renderSegments();
      drawTimeline();
      scheduleAutoSave(500);
    });
    startTd.appendChild(startInput);

    const endTd = document.createElement('td');
    endTd.className = 'col-time';
    const endInput = document.createElement('input');
    endInput.type = 'text';
    endInput.className = 'time';
    endInput.value = timecode(seg.end);
    endInput.setAttribute('aria-label', `Cue ${index + 1} end`);
    endInput.addEventListener('change', () => {
      pushUndoSnapshot();
      seg.end = Math.max(seg.start + 0.05, parseTime(endInput.value));
      if (seg.words && seg.words.length) {
        const lastW = seg.words[seg.words.length - 1];
        if (Number(lastW.end) > seg.end) lastW.end = seg.end;
      }
      renderSegments();
      drawTimeline();
      scheduleAutoSave(500);
    });
    endTd.appendChild(endInput);

    const textTd = document.createElement('td');
    const textInput = document.createElement('input');
    textInput.type = 'text';
    textInput.className = 'text';
    textInput.value = seg.text;
    textInput.setAttribute('aria-label', `Cue ${index + 1} subtitle text`);
    let editedInCue = false;
    textInput.addEventListener('input', () => {
      if (!editedInCue) {
        pushUndoSnapshot();
        editedInCue = true;
      }
      updateCueWordsAfterLineEdit(seg, textInput.value);
      scheduleAutoSave(600);
    });
    textInput.addEventListener('change', () => {
      editedInCue = false;
      renderSegments();
      drawTimeline();
    });
    textTd.appendChild(textInput);

    if (Array.isArray(seg.words) && seg.words.length) {
      const chipWrap = document.createElement('div');
      chipWrap.className = 'word-chips';
      seg.words.forEach((w, wIdx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'word-chip';
        if (selectedWordLoc && selectedWordLoc.cueIdx === index && selectedWordLoc.wordIdx === wIdx) {
          btn.classList.add('selected');
        }
        if (findQuery && String(w.text || '').toLowerCase().includes(findQuery)) {
          btn.classList.add('match-hit');
        }
        btn.dataset.start = w.start;
        btn.dataset.end = w.end;
        btn.textContent = w.text;
        btn.title = `${Number(w.start).toFixed(2)}s - ${Number(w.end).toFixed(2)}s (click to edit word or seek)`;
        btn.addEventListener('click', () => selectWord(index, wIdx));
        chipWrap.appendChild(btn);
      });
      textTd.appendChild(chipWrap);
    }

    const actTd = document.createElement('td');
    actTd.className = 'col-cue-act';
    const rowActs = document.createElement('div');
    rowActs.className = 'cue-row-actions';

    const splitBtn = document.createElement('button');
    splitBtn.type = 'button';
    splitBtn.className = 'icon-btn';
    splitBtn.title = 'Split cue';
    splitBtn.disabled = (seg.words || []).length < 2;
    splitBtn.innerHTML = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M16 3h5v5M4 20L21 3M8 3H3v5M14 14l7 7"/></svg>';
    splitBtn.addEventListener('click', () => splitCueAt(index));

    const mergeBtn = document.createElement('button');
    mergeBtn.type = 'button';
    mergeBtn.className = 'icon-btn';
    mergeBtn.title = 'Merge with next cue';
    mergeBtn.disabled = index >= segments.length - 1;
    mergeBtn.innerHTML = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M12 3v6M12 21v-6M7 6l5 4 5-4M7 18l5-4 5 4"/></svg>';
    mergeBtn.addEventListener('click', () => mergeWithNextCue(index));

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'icon-btn';
    delBtn.title = 'Delete cue';
    delBtn.innerHTML = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/></svg>';
    delBtn.addEventListener('click', () => {
      pushUndoSnapshot();
      segments.splice(index, 1);
      closeWordInspector();
      drawTimeline();
      scheduleAutoSave(300);
    });

    rowActs.appendChild(splitBtn);
    rowActs.appendChild(mergeBtn);
    rowActs.appendChild(delBtn);
    actTd.appendChild(rowActs);

    tr.appendChild(numTd);
    tr.appendChild(startTd);
    tr.appendChild(endTd);
    tr.appendChild(textTd);
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  });

  $('segmentCount').textContent = `${segments.length} cue${segments.length === 1 ? '' : 's'}`;
}

// ---------- Developer Diagnostics (Settings -> Show Diagnostics Only) ----------
function renderDiagnosticsHealthFallback() {
  if (!lastHealthSnapshot) return;
  const h = lastHealthSnapshot;
  const gpu = h.gpu || {};
  const cards = [
    ['STATUS', 'Connected'],
    ['GPU', gpu.available ? `${gpu.name} (${gpu.memory_free_mb ?? '?'} MB free / ${gpu.memory_total_mb ?? '?'} MB)` : 'Not available'],
    ['DEVICE / COMPUTE', `${h.device || '—'} / ${h.compute_type || '—'}`],
    ['CT2 CUDA COUNT', String(h.ct2_cuda_count ?? 0)],
    ['ORT PROVIDERS', (h.ort_providers || []).join(', ') || '—'],
  ];
  if ($('diagGrid').children.length === 0) {
    $('diagGrid').innerHTML = cards
      .map(([k, v]) => `<div class="diag-item"><small>${k}</small><strong>${v}</strong></div>`)
      .join('');
  }
}

function renderComparison(result) {
  const wrap = $('comparisonWrap');
  const dList = $('disagreementList');
  const tList = $('termChangeList');
  dList.innerHTML = '';
  tList.innerHTML = '';

  const indText = result.indic_raw_text || '';
  const hinText = result.hinglish_raw_text || '';
  const whiText = result.whisper_raw_text || '';
  const finalText = result.script_text || '';

  if (!indText && !hinText && !whiText) {
    wrap.classList.add('hidden');
    return;
  }
  wrap.classList.remove('hidden');

  $('compareWhisperText').textContent = whiText || result.raw_text || '—';
  if (hinText && !indText) {
    $('compareSecondaryLabel').textContent = 'HINGLISH CANDIDATE';
    $('compareIndicText').textContent = hinText;
  } else {
    $('compareSecondaryLabel').textContent = 'INDICCONFORMER CANDIDATE';
    $('compareIndicText').textContent = indText || 'Not run';
  }
  $('finalCompareLabel').textContent = `FINAL OUTPUT (${formatScriptModeLabel(result.script_mode)})`;
  $('compareFinalText').textContent = finalText || '—';

  const comp = result.comparison || {};
  const dis = comp.disagreements || [];
  const xfers = comp.evidence_transfers || comp.term_normalizations || [];
  $('disagreeCount').textContent = dis.length;

  dis.slice(0, 24).forEach((d) => {
    const p = document.createElement('span');
    p.className = 'disagree-pill';
    p.textContent = `[${Number(d.start).toFixed(1)}s] ${d.primary_text || d.indic_text || '—'} <> ${d.secondary_text || d.whisper_text || '—'}`;
    p.title = `${d.reason} (similarity=${d.similarity ?? 0})`;
    p.addEventListener('click', () => seekPlayer(d.start, true));
    dList.appendChild(p);
  });

  if (!xfers.length) {
    const none = document.createElement('span');
    none.className = 'term-pill';
    none.textContent = 'No cross-model Latin evidence transfers';
    tList.appendChild(none);
  } else {
    xfers.slice(0, 24).forEach((c) => {
      const p = document.createElement('span');
      p.className = 'term-pill';
      p.textContent = `${c.original} -> ${c.selected || c.normalized} [${Number(c.start).toFixed(1)}s]`;
      tList.appendChild(p);
    });
  }
}

function renderDiagnostics(result) {
  const d = result.diagnostics || {};
  const aq = result.audio_quality || d.audio_quality || {};
  const ar = result.alignment_report || {};
  const pr = result.punctuation_report || {};
  const gpuAfter = d.gpu_after || {};
  const cov = d.audio_coverage_ratio != null ? `${(d.audio_coverage_ratio * 100).toFixed(1)}%` : '—';

  const cards = [
    ['ENGINE / MODEL', `${d.engine || '—'} (${d.model_name || '—'})`],
    ['DEVICE / PROVIDER', `${d.device || '—'} (${d.provider || '—'})`],
    ['AUDIO QUALITY', aq.speech_level_dbfs != null ? `RMS ${aq.rms_dbfs} dBFS · SNR ~${aq.estimated_snr_db} dB · ${d.audio_enhancement_applied || 'none'}` : '—'],
    ['EXTRACT / ENHANCE', `${(d.audio_extract_sec || 0).toFixed(2)}s${d.audio_cache_hit ? ' (cache)' : ''} / ${(d.audio_enhance_sec || 0).toFixed(2)}s`],
    ['LOAD / ASR TIME', `${(d.model_load_sec || 0).toFixed(2)}s / ${(d.transcribe_sec || 0).toFixed(2)}s`],
    ['ALIGN / PUNCT / SEG', `${d.alignment_method || '—'} / ${pr.applied ? pr.model_name : 'off'} / ${d.segmentation_method || '—'}`],
    ['WORDS -> CUES', `${d.word_count ?? 0} -> ${d.cue_count ?? 0}`],
    ['AUDIO COVERAGE', cov],
    ['GPU MEMORY', gpuAfter.available ? `${gpuAfter.name} (${gpuAfter.memory_free_mb ?? '?'} MB free / ${gpuAfter.memory_total_mb ?? '?'} MB)` : 'Not available'],
    ['TOTAL PIPELINE', `${(d.total_sec || 0).toFixed(2)}s`],
  ];

  $('diagGrid').innerHTML = cards
    .map(([k, v]) => `<div class="diag-item"><small>${k}</small><strong>${v}</strong></div>`)
    .join('');

  const notes = [
    ...(d.alignment_limitations || ar.limitations || []),
    ...(pr.limitations || []),
    ar.zero_duration_fixed ? `Repaired ${ar.zero_duration_fixed} zero-duration token(s).` : '',
    ar.overlaps_fixed ? `Trimmed ${ar.overlaps_fixed} overlapping token boundary(s).` : '',
    ar.anomalous_tails_capped ? `Capped ${ar.anomalous_tails_capped} stretched trailing token(s).` : '',
  ].filter(Boolean);
  $('alignmentNotes').textContent = notes.join(' · ') || 'No alignment limitations reported.';
}

// ---------- Re-Apply Format & Export ----------
async function applyResegment() {
  if (!currentProjectId && !currentJob) return;
  try {
    await flushPendingSave();
    const endpoint = currentProjectId
      ? `/api/projects/${encodeURIComponent(currentProjectId)}/resegment`
      : `/api/jobs/${encodeURIComponent(currentJob)}/resegment`;
    const data = await apiClient.postJson(endpoint, {
      source_candidate: $('liveCandidate').value,
      max_words_per_line: Number($('liveMaxWords').value),
      script_mode: $('liveScriptMode').value,
      enable_punctuation: backendDefaults.enable_punctuation,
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
  } catch (err) {
    setSaveState('error', 'Save failed');
    showError(err.message, false);
  }
}

$('resegmentBtn').addEventListener('click', applyResegment);
$('devApplyCandidateBtn').addEventListener('click', async () => {
  await applyResegment();
  if (currentProjectId) await navigateTo('editor');
});

$('exportBtn').addEventListener('click', async () => {
  if ((!currentProjectId && !currentJob) || isExporting) return;
  if (!Array.isArray(segments) || segments.length === 0) {
    showError('There are no subtitle cues to export yet.', false);
    return;
  }
  if ($('errorBox')) $('errorBox').classList.add('hidden');
  isExporting = true;
  $('exportBtn').disabled = true;
  try {
    if (document.activeElement && document.activeElement !== $('exportBtn') && typeof document.activeElement.blur === 'function') {
      document.activeElement.blur();
    }
    await flushPendingSave();
    const format = $('exportFormat').value || 'srt';
    const baseName = apiClient.sanitizeFilename(currentProjectName || 'subtitles', 'subtitles');
    const targetName = baseName.toLowerCase().endsWith(`.${format}`) ? baseName : `${baseName}.${format}`;
    const endpoint = currentProjectId
      ? `/api/projects/${encodeURIComponent(currentProjectId)}/export`
      : `/api/jobs/${encodeURIComponent(currentJob)}/export`;
    const data = await apiClient.postJson(endpoint, { segments, format });
    const outcome = await apiClient.downloadFile(data.download_url, targetName);
    if (outcome?.saved) {
      const savedBase = String(outcome.path || targetName).split(/[\\/]/).pop() || targetName;
      setSaveState('saved', `Exported ${savedBase}`);
      setTimeout(() => {
        if (!hasUnsavedChanges && $('saveStatusText')?.textContent?.startsWith('Exported ')) {
          setSaveState('saved', 'Saved');
        }
      }, 4500);
    }
  } catch (err) {
    setSaveState('error', 'Export failed');
    showError(err.message || 'Could not export subtitle file.', false);
  } finally {
    isExporting = false;
    $('exportBtn').disabled = false;
  }
});

// ---------- Settings Events ----------
$('prefTheme').addEventListener('change', () => {
  const val = $('prefTheme').value;
  saveUiPrefs({ theme: val });
  applyTheme(val);
});

$('prefMaxWords').addEventListener('change', () => {
  const val = $('prefMaxWords').value;
  saveUiPrefs({ maxWords: val });
  $('maxWords').value = val;
  updateCreateSummary();
});

$('prefWritingStyle').addEventListener('change', () => {
  const val = $('prefWritingStyle').value;
  saveUiPrefs({ writingStyle: val });
  populateScriptSelect($('scriptMode'), $('language').value);
});

$('prefExportFormat').addEventListener('change', () => {
  const val = $('prefExportFormat').value;
  saveUiPrefs({ exportFormat: val });
  $('exportFormat').value = val;
});

$('prefPerfProfile').addEventListener('change', async () => {
  const val = $('prefPerfProfile').value;
  saveUiPrefs({ performanceProfile: val });
  backendDefaults.performance_profile = val;
  if (apiClient.connected || !apiClient.isHostedOrigin) {
    try {
      const cfg = await apiClient.getJson('/api/config');
      const nextSettings = { ...(cfg.settings || {}), engine: 'auto_route', performance_profile: val };
      await apiClient.postJson('/api/config', nextSettings);
      await refreshDesktopSetupStatus({ autoOpenIfNeeded: false });
    } catch (err) {
      recordDeveloperLog(`Profile update failed: ${err.message}`);
    }
  }
});

async function runHardwareVerification(btnEl) {
  if (btnEl) btnEl.disabled = true;
  try {
    await apiClient.postJson('/api/hardware/smoke-test', {});
    await refreshDesktopSetupStatus({ autoOpenIfNeeded: false });
  } catch (err) {
    showError(err.message, false);
  } finally {
    if (btnEl) btnEl.disabled = false;
  }
}

$('verifyHwBtn').addEventListener('click', () => runHardwareVerification($('verifyHwBtn')));
$('onboardingVerifyHwBtn').addEventListener('click', () => runHardwareVerification($('onboardingVerifyHwBtn')));

$('openOnboardingBtn').addEventListener('click', async () => {
  openOnboardingModal();
  await refreshDesktopSetupStatus({ autoOpenIfNeeded: false });
});

$('cleanCacheBtn').addEventListener('click', async () => {
  $('cleanCacheBtn').disabled = true;
  try {
    await apiClient.postJson('/api/storage/cleanup', {});
    await refreshDesktopSetupStatus({ autoOpenIfNeeded: false });
  } catch (err) {
    showError(err.message, false);
  } finally {
    $('cleanCacheBtn').disabled = false;
  }
});

$('onboardingCloseBtn').addEventListener('click', () => closeOnboardingModal());

$('onboardingContinueBtn').addEventListener('click', async () => {
  try {
    await apiClient.postJson('/api/onboarding/complete', {});
  } catch (_) {
    // Allow continuing even if offline/disconnected in browser preview
  }
  closeOnboardingModal();
});

$('onboardingBrowseImportBtn').addEventListener('click', async () => {
  if (!isTauriDesktop) return;
  try {
    const picked = await invokeTauri('pick_model_folder');
    if (picked) {
      $('onboardingImportPath').value = picked;
    }
  } catch (err) {
    recordDeveloperLog(`Folder picker failed: ${err.message}`);
  }
});

$('onboardingImportBtn').addEventListener('click', async () => {
  const folderPath = $('onboardingImportPath').value.trim();
  const resBox = $('onboardingImportResult');
  if (!folderPath) {
    resBox.textContent = 'Enter or select a folder path first.';
    resBox.classList.remove('hidden');
    return;
  }
  $('onboardingImportBtn').disabled = true;
  resBox.textContent = 'Scanning & verifying model files…';
  resBox.classList.remove('hidden');
  try {
    const res = await apiClient.postJson('/api/models/import', {
      folder_path: folderPath,
      copy_into_cache: Boolean($('onboardingCopyImport').checked),
      verify_load: false,
    });
    const impCount = (res.imported || []).length;
    const skipCount = (res.skipped_already_installed || []).length;
    const modeLabel = $('onboardingCopyImport').checked ? 'copied into app folder' : 'registered in place (no duplicate copy)';
    resBox.textContent = `Imported ${impCount} model(s) (${modeLabel}); ${skipCount} already installed.`;
    await refreshDesktopSetupStatus({ autoOpenIfNeeded: false });
  } catch (err) {
    resBox.textContent = err.message;
  } finally {
    $('onboardingImportBtn').disabled = false;
  }
});

async function pollModelDownload(jobId) {
  try {
    const job = await apiClient.getJson(`/api/models/downloads/${encodeURIComponent(jobId)}`);
    const pct = Math.max(0, Math.min(100, Number(job.progress || 0)));
    $('onboardingProgressFill').style.width = `${pct}%`;
    $('onboardingProgressText').textContent = job.message || `${Math.round(pct)}%`;
    if (job.status === 'completed' || job.status === 'error' || job.status === 'cancelled') {
      if (downloadPollTimer) {
        clearInterval(downloadPollTimer);
        downloadPollTimer = null;
      }
      activeDownloadJobId = null;
      $('onboardingInstallBtn').disabled = false;
      $('onboardingCancelDlBtn').disabled = false;
      await refreshDesktopSetupStatus({ autoOpenIfNeeded: false });
      if (job.status === 'error') {
        $('onboardingProgressText').textContent = job.error || 'Download failed.';
      }
    }
  } catch (err) {
    recordDeveloperLog(`Download status poll error: ${err.message}`);
  }
}

$('onboardingInstallBtn').addEventListener('click', async () => {
  const checked = Array.from($('onboardingPacksGrid').querySelectorAll('input[type="checkbox"]:checked'))
    .filter((cb) => !cb.disabled)
    .map((cb) => cb.value);
  if (!checked.length) {
    try {
      await apiClient.postJson('/api/onboarding/complete', {});
    } catch (_) { }
    closeOnboardingModal();
    return;
  }
  $('onboardingInstallBtn').disabled = true;
  $('onboardingProgressWrap').classList.remove('hidden');
  $('onboardingProgressFill').style.width = '2%';
  $('onboardingProgressText').textContent = 'Starting language pack setup…';
  try {
    const started = await apiClient.postJson('/api/models/download', { packs: checked });
    activeDownloadJobId = started.job_id;
    if (downloadPollTimer) clearInterval(downloadPollTimer);
    downloadPollTimer = setInterval(() => pollModelDownload(activeDownloadJobId), 800);
    await pollModelDownload(activeDownloadJobId);
  } catch (err) {
    $('onboardingProgressText').textContent = err.message;
    $('onboardingInstallBtn').disabled = false;
  }
});

$('onboardingCancelDlBtn').addEventListener('click', async () => {
  if (!activeDownloadJobId) return;
  $('onboardingCancelDlBtn').disabled = true;
  try {
    await apiClient.postJson(`/api/models/downloads/${encodeURIComponent(activeDownloadJobId)}/cancel`, {});
  } catch (_) { }
});

$('devModeToggle').addEventListener('change', () => {
  const enabled = $('devModeToggle').checked;
  saveUiPrefs({ devMode: enabled });
  $('devDiagnosticsSection').classList.toggle('hidden', !enabled);
});

function applyHostedInputSpec(sourceInputEl) {
  if (!apiClient.isHostedOrigin || !sourceInputEl) return true;
  const raw = sourceInputEl.value.trim();
  try {
    const parsed = parseHostedBackendSpec(raw || LOCAL_BACKEND_ORIGIN);
    apiClient.setHostedBackend(parsed.baseUrl, parsed.token || apiClient.authToken);
    return true;
  } catch (err) {
    showError(err.message, false);
    return false;
  }
}

if ($('applyHostedBackendBtn')) {
  $('applyHostedBackendBtn').addEventListener('click', () => {
    if (applyHostedInputSpec($('settingsHostedBackendInput'))) {
      connectToLocalBackend({ userInitiated: true });
    }
  });
}

if ($('copyWebPairUrlBtn')) {
  $('copyWebPairUrlBtn').addEventListener('click', async () => {
    if (!isTauriDesktop) return;
    try {
      const conn = await invokeTauri('get_backend_connection');
      if (!conn || !conn.base_url || !conn.token) {
        showError('Local desktop backend is not ready to pair yet.', false);
        return;
      }
      const pairUrl = `https://subtitle-studio-sepia.vercel.app/#backend=${encodeURIComponent(conn.base_url)}&token=${encodeURIComponent(conn.token)}`;
      await navigator.clipboard.writeText(pairUrl);
      const prevText = $('copyWebPairUrlBtn').textContent;
      $('copyWebPairUrlBtn').textContent = 'Copied!';
      setTimeout(() => {
        if ($('copyWebPairUrlBtn')) $('copyWebPairUrlBtn').textContent = prevText;
      }, 2500);
    } catch (err) {
      showError(`Could not copy Vercel pairing URL: ${err.message}`, false);
    }
  });
}

if ($('moveModelsDirBtn')) {
  $('moveModelsDirBtn').addEventListener('click', async () => {
    if (!isTauriDesktop) return;
    try {
      const picked = await invokeTauri('pick_model_folder');
      if (!picked) return;
      $('moveModelsDirBtn').disabled = true;
      $('moveModelsDirBtn').textContent = 'Moving & verifying…';
      await apiClient.postJson('/api/storage/paths', {
        kind: 'models',
        dest_dir: picked,
        copy_existing: true,
        verify_sha256: true,
        delete_source: false,
      });
      await refreshDesktopSetupStatus({ autoOpenIfNeeded: false });
      if ($('settingsPathsSummary')) {
        $('settingsPathsSummary').textContent += ' (Verified copy registered; original kept intact)';
      }
    } catch (err) {
      showError(err.message || 'Could not update model folder.', false);
    } finally {
      if ($('moveModelsDirBtn')) {
        $('moveModelsDirBtn').disabled = false;
        $('moveModelsDirBtn').textContent = 'Change model folder';
      }
    }
  });
}

[$('connectLocalBtn'), $('bannerConnectBtn'), $('settingsConnectBtn')].forEach((btn) => {
  if (!btn) return;
  btn.addEventListener('click', () => {
    if (apiClient.isHostedOrigin) {
      const srcEl = btn === $('settingsConnectBtn') ? $('settingsHostedBackendInput') : $('hostedBackendInput');
      if (!applyHostedInputSpec(srcEl)) return;
    }
    connectToLocalBackend({ userInitiated: true });
  });
});

function showError(message, showProgress = false) {
  $('errorBox').textContent = message;
  $('errorBox').classList.remove('hidden');
  recordDeveloperLog(message);
  if (!showProgress && !$('progressPanel').classList.contains('hidden')) {
    $('progressPanel').classList.add('hidden');
  }
  updateNewProjectActionStates();
}

initApp();
