import { create } from 'zustand';
import { api, ApiError, connectEvents, mediaUrl } from './api';
import { player } from '../audio/player';
import type {
  AnalysisPrefs, BootState, Capabilities, Choices, JobEvent, Kind, ModelInfo, Prefs, Recording, ResultData,
  SessionState, SheetData, SheetSettings, Suggestion, ViewPrefs,
} from './types';

export type Tab = 'sheet' | 'roll' | 'notes' | 'chords';
/** Top-level sections: the transcription studio and the training dashboard pages. */
export type Section = 'studio' | 'training' | 'benchmarks' | 'models' | 'colab';
export type Source = 'notes' | 'recording';

export interface Toast { id: number; tone: 'info' | 'error' | 'success'; text: string; path?: string }

export interface SheetSlot {
  settings: SheetSettings | null;
  data: SheetData | null;
  summary: string;
  building: boolean;
  error: string | null;
}

export interface ModelDetails {
  frame: number; onset: number; offset: number; pitch_dependent: boolean; version: string;
  registers: { name: string; frame: number; onset: number; offset: number }[];
  release?: { threshold: unknown; ms: unknown };
}

interface State {
  ready: boolean;
  connected: boolean;
  bootError: string | null;
  app: string;
  version: string;
  models: ModelInfo[];
  model: string | null;
  choices: Choices | null;
  capabilities: Capabilities | null;
  dialogs: boolean;
  prefs: Prefs | null;
  recording: Recording | null;
  results: Partial<Record<Kind, ResultData>>;
  rendered: Partial<Record<Kind, number>>; // render version per kind (0 = not rendered)
  kind: Kind;
  tab: Tab;
  section: Section;
  analysisOpen: boolean;
  pathPrompt: null | { kind: string; resolve: (path: string | null) => void };
  jobs: Record<number, JobEvent>;
  sheets: Record<Kind, SheetSlot>;
  source: Source;
  recordingVersion: number;
  toasts: Toast[];
  modelDetails: Record<string, ModelDetails | { error: string }>;
}

const emptySlot = (): SheetSlot => ({ settings: null, data: null, summary: '', building: false, error: null });

export const useStore = create<State>(() => ({
  ready: false,
  connected: true,
  bootError: null,
  app: 'Piano Notes Studio',
  version: '',
  models: [],
  model: null,
  choices: null,
  capabilities: null,
  dialogs: false,
  prefs: null,
  recording: null,
  results: {},
  rendered: {},
  kind: 'own',
  tab: 'sheet',
  section: 'studio',
  analysisOpen: false,
  pathPrompt: null,
  jobs: {},
  sheets: { own: emptySlot(), bytedance: emptySlot() },
  source: 'notes',
  recordingVersion: 0,
  toasts: [],
  modelDetails: {},
}));

const set = useStore.setState;
const get = useStore.getState;

// ------------------------------------------------------------------ toasts

let toastId = 0;
export function toast(text: string, tone: Toast['tone'] = 'info', path?: string) {
  const id = ++toastId;
  set((s) => ({ toasts: [...s.toasts.slice(-3), { id, tone, text, path }] }));
  setTimeout(() => dismissToast(id), tone === 'error' ? 9000 : 4500);
}
export function dismissToast(id: number) {
  set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
}
function fail(error: unknown) {
  toast(error instanceof Error ? error.message : String(error), 'error');
}

// ------------------------------------------------------------------ boot and events

export async function init() {
  try {
    const boot = await api<BootState>('state');
    set({
      ready: true, app: boot.app, version: boot.version, models: boot.models, model: boot.model,
      choices: boot.choices, capabilities: boot.capabilities, dialogs: boot.dialogs, prefs: boot.prefs,
    });
    applyTheme(boot.prefs.theme);
    player.setVolume(boot.prefs.view.volume);
    player.setGain(boot.prefs.view.gain);
    for (const job of boot.jobs) set((s) => ({ jobs: { ...s.jobs, [job.id]: { ...job, type: 'job', state: 'progress' } } }));
    applySession(boot.session);
    for (const kind of Object.keys(boot.session.results) as Kind[]) afterResult(kind, false);
  } catch (error) {
    set({ bootError: error instanceof ApiError ? error.message : String(error) });
    return;
  }
  connectEvents(onEvent, (connected) => set({ connected }));
}

function onEvent(event: any) {
  if (event.type === 'job') return onJob(event as JobEvent);
  if (event.type === 'capabilities') return set({ capabilities: event.capabilities as Capabilities });
  if (event.type === 'dropped') return void openPath(event.path as string);
}

function onJob(job: JobEvent) {
  if (job.state === 'started' || job.state === 'progress') {
    set((s) => ({ jobs: { ...s.jobs, [job.id]: job } }));
    return;
  }
  set((s) => {
    const jobs = { ...s.jobs };
    delete jobs[job.id];
    return { jobs };
  });
  if (job.state === 'error') return toast(`${job.label} failed: ${job.error}`, 'error');
  if (job.state === 'cancelled') return toast(`${job.label}: cancelled`);
  const result = job.result ?? {};
  if (job.name === 'transcribe' || job.name === 'bytedance') {
    const data = result.result as ResultData;
    set((s) => ({ results: { ...s.results, [data.kind]: data }, rendered: { ...s.rendered, [data.kind]: 0 } }));
    player.forget(`/media/render-${data.kind}`);
    afterResult(data.kind, true);
    const seconds = data.summary.analysis_seconds ?? job.seconds;
    toast(`${data.summary.notes} notes found${seconds ? ` in ${seconds.toFixed(1)} s` : ''}`, 'success');
  } else if (job.name === 'render') {
    const kind = result.kind as Kind;
    set((s) => ({ rendered: { ...s.rendered, [kind]: (s.rendered[kind] ?? 0) + 1 + Math.random() } }));
    if (get().kind === kind && get().source === 'notes') void syncSource();
  } else if (job.name === 'beats') {
    applySuggestion(result.kind as Kind, result.suggestion as Suggestion, true);
  }
}

function applySession(session: SessionState) {
  const before = get().recording?.path;
  const results = session.results;
  const rendered: Partial<Record<Kind, number>> = {};
  for (const kind of session.rendered) rendered[kind] = 1;
  const kinds = Object.keys(results) as Kind[];
  set((s) => ({
    recording: session.recording,
    results,
    rendered,
    recordingVersion: session.recording?.path !== before ? s.recordingVersion + 1 : s.recordingVersion,
    kind: kinds.includes(s.kind) ? s.kind : (kinds[0] ?? 'own'),
    sheets: Object.fromEntries((['own', 'bytedance'] as Kind[]).map((k) => [k, results[k] ? s.sheets[k] : emptySlot()])) as Record<Kind, SheetSlot>,
  }));
  if (session.recording?.path !== before) {
    player.reset();
  }
  player.timelineDuration = session.recording?.duration ?? Math.max(0, ...kinds.map((k) => results[k]!.duration));
  if (!kinds.length && session.recording) set({ source: 'recording' });
  void syncSource();
}

/** A result arrived or was opened: detect tempo/key, build the sheet, render its audio. */
function afterResult(kind: Kind, focus: boolean) {
  if (focus) set({ kind, tab: get().tab === 'notes' || get().tab === 'chords' ? get().tab : 'sheet', source: 'notes' });
  set((s) => ({ sheets: { ...s.sheets, [kind]: { ...emptySlot(), building: true } } }));
  void autoDetect(kind);
  if (!get().rendered[kind]) void renderAudio(kind);
  void syncSource();
}

// ------------------------------------------------------------------ files

export async function openFile(kind: 'open' | 'audio' | 'json' = 'open') {
  if (Object.values(get().jobs).some((j) => j.name === 'transcribe' || j.name === 'bytedance')) {
    return toast('Wait for the analysis to finish or cancel it first.');
  }
  try {
    if (!get().dialogs) {
      const path = await askPath(kind);
      if (path) await openPath(path);
      return;
    }
    const reply = await api('open_dialog', { kind });
    if (reply.cancelled) return;
    onOpened(reply);
  } catch (error) {
    fail(error);
  }
}

export async function openPath(path: string) {
  try {
    onOpened(await api('open_path', { path }));
  } catch (error) {
    fail(error);
  }
}

function onOpened(reply: any) {
  player.reset();
  set({ prefs: reply.prefs, sheets: { own: emptySlot(), bytedance: emptySlot() }, rendered: {} });
  applySession(reply.session as SessionState);
  if (reply.opened === 'result') {
    for (const kind of Object.keys(reply.session.results) as Kind[]) afterResult(kind, kind === reply.kind);
    toast(`Opened ${reply.session.recording?.name ?? 'saved result'}`);
  } else {
    set({ source: 'recording', tab: 'roll' });
    void syncSource();
  }
}

export async function closeFile() {
  player.reset();
  const reply = await api('close_file');
  set({ sheets: { own: emptySlot(), bytedance: emptySlot() }, rendered: {} });
  applySession(reply.session);
}

export async function forgetRecent(path: string) {
  const reply = await api('forget_recent', { path });
  set({ prefs: reply.prefs });
}

function askPath(kind: string): Promise<string | null> {
  return new Promise((resolve) => set({ pathPrompt: { kind, resolve } }));
}
export function answerPath(path: string | null) {
  const prompt = get().pathPrompt;
  set({ pathPrompt: null });
  prompt?.resolve(path && path.trim() ? path.trim().replace(/^"|"$/g, '') : null);
}

export async function chooseModelFile() {
  try {
    if (!get().dialogs) {
      const path = await askPath('model');
      if (path) setModel(path);
      return;
    }
    const reply = await api('open_dialog', { kind: 'model' });
    if (reply.cancelled) return;
    set({ models: reply.models });
    setModel(reply.path);
  } catch (error) {
    fail(error);
  }
}

// ------------------------------------------------------------------ prefs

let prefsTimer = 0;
const pendingPrefs: Record<string, any> = {};
export function savePrefs(changes: Partial<Prefs> | Record<string, any>) {
  const prefs = get().prefs;
  if (!prefs) return;
  const merged: any = { ...prefs };
  for (const [key, value] of Object.entries(changes)) {
    merged[key] = value && typeof value === 'object' && !Array.isArray(value) ? { ...(prefs as any)[key], ...value } : value;
    pendingPrefs[key] = merged[key];
  }
  set({ prefs: merged });
  clearTimeout(prefsTimer);
  prefsTimer = window.setTimeout(() => {
    const values = { ...pendingPrefs };
    for (const key of Object.keys(pendingPrefs)) delete pendingPrefs[key];
    void api('prefs', { values }).catch(() => undefined);
  }, 400);
}

export function setAnalysis(changes: Partial<AnalysisPrefs>) {
  savePrefs({ analysis: changes });
}

export function setView(changes: Partial<ViewPrefs>) {
  savePrefs({ view: changes });
  if (changes.volume !== undefined) player.setVolume(changes.volume);
  if (changes.gain !== undefined) player.setGain(changes.gain);
}

export function applyTheme(theme: 'light' | 'dark') {
  document.documentElement.dataset.theme = theme;
}

export function toggleTheme() {
  const theme = get().prefs?.theme === 'dark' ? 'light' : 'dark';
  applyTheme(theme);
  savePrefs({ theme });
}

export function setModel(path: string) {
  set({ model: path });
  savePrefs({ model: path });
  void loadModelDetails(path);
}

export async function loadModelDetails(path: string | null) {
  if (!path || get().modelDetails[path]) return;
  try {
    const reply = await api('model_details', { path });
    set((s) => ({ modelDetails: { ...s.modelDetails, [path]: reply.details } }));
  } catch (error) {
    set((s) => ({ modelDetails: { ...s.modelDetails, [path]: { error: (error as Error).message } } }));
  }
}

// ------------------------------------------------------------------ analysis jobs

export async function transcribe() {
  const { model, prefs, recording } = get();
  if (!recording) return toast('Open a WAV recording first.');
  if (!model) return toast('Choose a model first.');
  try {
    player.pause();
    set({ analysisOpen: false });
    await api('transcribe', { model, ...prefs!.analysis });
  } catch (error) {
    fail(error);
  }
}

export async function runByteDance() {
  if (!get().recording) return toast('Open a WAV recording first.');
  try {
    player.pause();
    await api('bytedance', { device: get().prefs!.analysis.device });
  } catch (error) {
    fail(error);
  }
}

export async function cancelJob(id: number) {
  await api('cancel', { id }).catch(fail);
}

async function renderAudio(kind: Kind) {
  try {
    const reply = await api('render_audio', { kind });
    if (reply.ready) {
      set((s) => ({ rendered: { ...s.rendered, [kind]: s.rendered[kind] || 1 } }));
      void syncSource();
    }
  } catch (error) {
    if (!(error instanceof ApiError && error.status === 409)) fail(error);
  }
}

// ------------------------------------------------------------------ playback source

export function selectKind(kind: Kind) {
  if (!get().results[kind]) return;
  set({ kind });
  if (!get().sheets[kind].data && !get().sheets[kind].building) void autoDetect(kind);
  void syncSource();
}

export function setSource(source: Source) {
  set({ source });
  void syncSource();
}

export function sourceUrl(): string | null {
  const { source, kind, recording, rendered, recordingVersion, results } = get();
  if (source === 'recording' || !results[kind]) {
    return recording ? mediaUrl('recording', recordingVersion) : null;
  }
  return rendered[kind] ? mediaUrl(`render-${kind}`, rendered[kind]!) : null;
}

let lastUrl: string | null | undefined;
async function syncSource() {
  const url = sourceUrl();
  if (url === lastUrl && player.state.url === url) return;
  lastUrl = url;
  await player.setSource(url);
}

// ------------------------------------------------------------------ sheet

function defaultSettings(suggestion: Suggestion): SheetSettings {
  const prefs = get().prefs!.sheet;
  return {
    bpm: suggestion.bpm, key: suggestion.key, time: suggestion.time, offset: suggestion.offset,
    grid: prefs.grid, split: 60, min_note_ms: prefs.min_note_ms, follow_beats: prefs.follow_beats,
    pedal_simplify: prefs.pedal_simplify, constraint_weight: prefs.constraint_weight, refit: prefs.refit,
    title: '',
  };
}

export async function autoDetect(kind: Kind = get().kind) {
  const prefs = get().prefs!.sheet;
  const current = get().sheets[kind].settings;
  set((s) => ({ sheets: { ...s.sheets, [kind]: { ...s.sheets[kind], building: true, error: null } } }));
  try {
    const reply = await api('sheet_suggest', {
      kind, constraint_weight: current?.constraint_weight ?? prefs.constraint_weight,
      beat_this: prefs.beat_this, pm2s: prefs.pm2s,
    });
    applySuggestion(kind, reply.suggestion, false, !!reply.job);
  } catch (error) {
    set((s) => ({ sheets: { ...s.sheets, [kind]: { ...s.sheets[kind], building: false, error: (error as Error).message } } }));
  }
}

function applySuggestion(kind: Kind, suggestion: Suggestion, refined: boolean, refining = false) {
  const slot = get().sheets[kind];
  const base = slot.settings ?? defaultSettings(suggestion);
  const settings = { ...base, bpm: suggestion.bpm, key: suggestion.key, time: suggestion.time, offset: suggestion.offset };
  set((s) => ({
    sheets: { ...s.sheets, [kind]: { ...s.sheets[kind], settings, summary: suggestion.summary + (refining ? ' · refining…' : '') } },
  }));
  void buildSheet(kind);
  if (refined) toast('Beats refined', 'success');
}

const seqs: Record<Kind, number> = { own: 0, bytedance: 0 };
const timers: Record<Kind, number> = { own: 0, bytedance: 0 };

export function updateSheet(changes: Partial<SheetSettings>, kind: Kind = get().kind, delay = 150) {
  const slot = get().sheets[kind];
  if (!slot.settings) return;
  set((s) => ({ sheets: { ...s.sheets, [kind]: { ...slot, settings: { ...slot.settings!, ...changes } } } }));
  const sticky: Record<string, any> = {};
  for (const key of ['grid', 'refit', 'follow_beats', 'pedal_simplify', 'constraint_weight', 'min_note_ms'] as const) {
    if (key in changes) sticky[key] = (changes as any)[key];
  }
  if (Object.keys(sticky).length) savePrefs({ sheet: sticky });
  clearTimeout(timers[kind]);
  timers[kind] = window.setTimeout(() => void buildSheet(kind), delay);
}

export async function buildSheet(kind: Kind = get().kind) {
  const settings = get().sheets[kind].settings;
  if (!settings || !get().results[kind]) return;
  const seq = ++seqs[kind];
  set((s) => ({ sheets: { ...s.sheets, [kind]: { ...s.sheets[kind], building: true } } }));
  try {
    const reply = await api('sheet_build', { kind, seq, settings });
    if (seq !== seqs[kind]) return;
    if (reply.stale) {
      set((s) => ({ sheets: { ...s.sheets, [kind]: { ...s.sheets[kind], building: false } } }));
      return;
    }
    set((s) => ({ sheets: { ...s.sheets, [kind]: { ...s.sheets[kind], data: reply.sheet as SheetData, building: false, error: null } } }));
  } catch (error) {
    if (seq !== seqs[kind]) return;
    set((s) => ({ sheets: { ...s.sheets, [kind]: { ...s.sheets[kind], building: false, error: (error as Error).message } } }));
  }
}

export function scaleTempo(factor: number) {
  const settings = get().sheets[get().kind].settings;
  if (!settings) return;
  const bpm = Math.round(settings.bpm * factor * 10) / 10;
  if (bpm < 20 || bpm > 300) return toast('Tempo must stay between 20 and 300 BPM.');
  updateSheet({ bpm }, get().kind, 0);
}

export async function shiftDownbeat(delta: number) {
  const kind = get().kind;
  const settings = get().sheets[kind].settings;
  if (!settings) return;
  try {
    const reply = await api('sheet_shift', { kind, settings, delta });
    updateSheet({ offset: reply.offset }, kind, 0);
  } catch (error) {
    fail(error);
  }
}

// ------------------------------------------------------------------ export

export type ExportKind = 'musicxml' | 'midi' | 'pdf' | 'json' | 'wav';
const EXPORT_LABELS: Record<ExportKind, string> = {
  musicxml: 'MusicXML', midi: 'MIDI', pdf: 'PDF', json: 'Result JSON', wav: 'Notes audio',
};

export async function exportFile(what: ExportKind) {
  const { kind, sheets, prefs } = get();
  if (!get().results[kind]) return toast('Analyze a recording or open a result first.');
  if (what === 'wav' && !get().rendered[kind]) return toast('The notes audio is still rendering.');
  try {
    let path: string | null | undefined;
    if (!get().dialogs) {
      path = await askPath(`save-${what}`);
      if (!path) return;
    }
    const reply = await api('export', {
      kind, what, path, settings: sheets[kind].settings ?? {},
      options: { note_names: prefs!.view.note_names, pedal_marks: prefs!.view.pedal_marks, dynamics: prefs!.view.dynamics },
    });
    if (reply.cancelled) return;
    toast(`${EXPORT_LABELS[what]} saved: ${reply.path.split(/[\\/]/).pop()}`, 'success', reply.path);
  } catch (error) {
    fail(error);
  }
}

export async function openInMuseScore() {
  const { kind, sheets } = get();
  if (!sheets[kind].settings) return toast('Build the sheet first.');
  try {
    await api('musescore', { kind, settings: sheets[kind].settings });
    toast('Opening in MuseScore…', 'success');
  } catch (error) {
    fail(error);
  }
}

export function reveal(path: string) {
  void api('reveal', { path }).catch(() => undefined);
}
