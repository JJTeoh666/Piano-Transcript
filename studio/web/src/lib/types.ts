export type Kind = 'own' | 'bytedance';

export interface ModelInfo { path: string; name: string; size_mb: number; rank: number }

export interface Envelope { times: number[]; peaks: number[] }

export interface Recording { path: string; name: string; duration: number; envelope: Envelope | null }

export interface NoteColumns {
  pitch: number[]; start: number[]; end: number[]; velocity: number[]; confidence: number[]; name: string[];
}

export interface Span { start: number; end: number }
export interface Chord extends Span { name: string }

export interface ResultSummary {
  notes: number; chords: number; pedals: number; duration: number; model: string;
  analysis_seconds: number | null; thresholds: string; overlap: number | null; overlap_blend: string | null;
  quiet_boost: boolean; velocity_correction: boolean;
}

export interface ResultData {
  kind: Kind; summary: ResultSummary; notes: NoteColumns; chords: Chord[]; pedals: Span[]; duration: number;
}

export interface SessionState {
  recording: Recording | null;
  results: Partial<Record<Kind, ResultData>>;
  rendered: Kind[];
}

export interface Choice<T = string> { value: T; label: string }

export interface Choices {
  keys: string[]; times: string[]; grids: string[]; refits: Choice[]; splits: Choice<number>[];
  devices: string[]; overlap_seconds: number[]; overlap_methods: Choice[];
}

export interface Capabilities {
  cuda: boolean; bytedance: boolean; beat_this: boolean; pm2s: boolean; musescore: boolean; error?: string;
}

export interface AnalysisPrefs {
  use_model_thresholds: boolean; frame: number; onset: number; offset: number; overlap: number;
  overlap_blend: string; normalize_quiet: boolean; compensate_velocity: boolean; device: string;
}

export interface ViewPrefs {
  note_names: boolean; pedal_marks: boolean; dynamics: boolean; zoom: number; panel: boolean;
  volume: number; gain: number;
}

export interface SheetPrefs {
  beat_this: boolean; pm2s: boolean; refit: string; grid: string; follow_beats: boolean;
  pedal_simplify: boolean; constraint_weight: number; min_note_ms: number;
}

export interface RecentFile { path: string; kind: 'audio' | 'result'; name: string }

export interface Prefs {
  model: string | null; theme: 'light' | 'dark'; recent: RecentFile[]; audio_dir: string | null;
  export_dir: string | null; analysis: AnalysisPrefs; view: ViewPrefs; sheet: SheetPrefs;
}

export interface SheetSettings {
  bpm: number; key: string; time: string; offset: number; grid: string; split: number; min_note_ms: number;
  follow_beats: boolean; pedal_simplify: boolean; constraint_weight: number; refit: string; title: string;
}

export interface TickTable { ticks: number[]; seconds: number[] }

export interface SheetData {
  musicxml: string; first_tick: number; divisions: number; measures: [number, number][];
  tick_table: TickTable; notes: number; dropped: number; bpm: number; title: string; summary: string;
  follows_beats: boolean;
}

export interface JobInfo { id: number; name: string; label: string; done: number; total: number }

export interface JobEvent extends JobInfo {
  type: 'job'; state: 'started' | 'progress' | 'done' | 'error' | 'cancelled';
  result?: any; error?: string | null; seconds?: number;
}

export interface Suggestion { bpm: number; offset: number; key: string; time: string; summary: string; beats: number }

export interface BootState {
  app: string; version: string; models: ModelInfo[]; model: string | null; choices: Choices; prefs: Prefs;
  session: SessionState; jobs: JobInfo[]; capabilities: Capabilities | null; dialogs: boolean;
}
