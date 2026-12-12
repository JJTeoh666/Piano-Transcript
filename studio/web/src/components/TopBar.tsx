import { useEffect, useRef, useState } from 'react';
import {
  cancelJob, closeFile, exportFile, openFile, openInMuseScore, runByteDance, selectKind, toggleTheme, transcribe,
  useStore,
} from '../lib/store';
import type { Kind } from '../lib/types';
import * as I from './Icons';

const KIND_LABEL: Record<Kind, string> = { own: 'Your model', bytedance: 'ByteDance' };
const SECTION_TITLES: Record<string, string> = {
  training: 'Training room', benchmarks: 'Training room', models: 'Model architectures', colab: 'Colab commands',
};

export function TopBar() {
  const recording = useStore((s) => s.recording);
  const results = useStore((s) => s.results);
  const kind = useStore((s) => s.kind);
  const theme = useStore((s) => s.prefs?.theme);
  const model = useStore((s) => s.models.find((m) => m.path === s.model));
  const capabilities = useStore((s) => s.capabilities);
  const jobs = useStore((s) => s.jobs);
  const analysing = Object.values(jobs).some((j) => j.name === 'transcribe' || j.name === 'bytedance');
  const kinds = Object.keys(results) as Kind[];
  const fileName = recording?.name ?? (kinds.length ? 'Saved result' : null);
  const section = useStore((s) => s.section);
  const studio = section === 'studio';

  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark" />
        <span className="brand-name">Piano Notes Studio</span>
      </div>
      {!studio && <span className="section-title">{SECTION_TITLES[section]}</span>}
      {studio && fileName && (
        <div className="file-chip" title={recording?.path}>
          <I.Wave size={15} />
          <span className="file-name">{fileName}</span>
          <button className="icon-btn tiny" title="Close file" onClick={() => void closeFile()} disabled={analysing}>
            <I.Close size={13} />
          </button>
        </div>
      )}
      {studio && kinds.length > 0 && (
        <div className="segmented" role="tablist" aria-label="Result">
          {(['own', 'bytedance'] as Kind[]).filter((k) => results[k]).map((k) => (
            <button key={k} role="tab" aria-selected={kind === k} className={kind === k ? 'on' : ''} onClick={() => selectKind(k)}>
              {KIND_LABEL[k]}
              <span className="count">{results[k]!.summary.notes}</span>
            </button>
          ))}
        </div>
      )}
      <div className="spacer" />
      <Jobs jobs={Object.values(jobs)} />
      {studio && (
        <button className="btn ghost" onClick={() => void openFile()} title="Open a recording or result (Ctrl+O)">
          <I.Open /> Open
        </button>
      )}
      {studio && recording && (
        <>
          <button className="btn primary" onClick={() => void transcribe()} disabled={analysing || !model}
            title={model ? `Transcribe with ${model.name}` : 'Choose a model'}>
            <I.Sparkle /> Transcribe
            <span className="btn-sub">{model?.name.replace(/\.pt$/, '') ?? 'no model'}</span>
          </button>
          <button className="btn" onClick={() => void runByteDance()} disabled={analysing || capabilities?.bytedance === false}
            title={capabilities?.bytedance === false ? 'ByteDance checkpoint not installed' : 'Transcribe with ByteDance to compare'}>
            <I.Compare /> Compare
          </button>
        </>
      )}
      {studio && <ExportMenu disabled={!results[kind]} musescore={capabilities?.musescore !== false} />}
      {studio && (
        <button className="icon-btn" title="Analysis settings" onClick={() => useStore.setState({ analysisOpen: true })}>
          <I.Sliders />
        </button>
      )}
      <button className="icon-btn" title={theme === 'dark' ? 'Light theme' : 'Dark theme'} onClick={toggleTheme}>
        {theme === 'dark' ? <I.Sun /> : <I.Moon />}
      </button>
    </header>
  );
}

function Jobs({ jobs }: { jobs: { id: number; label: string; done: number; total: number; name: string }[] }) {
  if (!jobs.length) return null;
  return (
    <div className="jobs">
      {jobs.map((job) => {
        const fraction = job.total ? job.done / job.total : 0;
        return (
          <div key={job.id} className="job" title={job.label}>
            <div className="job-text">
              <span>{job.label}</span>
              <span className="muted">{job.total ? `${Math.round(fraction * 100)}%` : '…'}</span>
            </div>
            <div className={`bar ${job.total ? '' : 'indeterminate'}`}><div style={{ width: `${fraction * 100}%` }} /></div>
            <button className="icon-btn tiny" title="Cancel" onClick={() => void cancelJob(job.id)}><I.Close size={13} /></button>
          </div>
        );
      })}
    </div>
  );
}

function ExportMenu({ disabled, musescore }: { disabled: boolean; musescore: boolean }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent) => {
      if (!ref.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener('mousedown', close);
    return () => window.removeEventListener('mousedown', close);
  }, [open]);
  const item = (label: string, hint: string, action: () => void) => (
    <button className="menu-item" onClick={() => { setOpen(false); action(); }}>
      <span>{label}</span><span className="muted">{hint}</span>
    </button>
  );
  return (
    <div className="menu-wrap" ref={ref}>
      <button className="btn" disabled={disabled} onClick={() => setOpen(!open)}>
        <I.Download /> Export <I.Chevron size={14} />
      </button>
      {open && (
        <div className="menu" role="menu">
          <div className="menu-label">Sheet music</div>
          {item('MusicXML', '.musicxml', () => void exportFile('musicxml'))}
          {item('MIDI', '.mid · as written', () => void exportFile('midi'))}
          {item('PDF', 'printable pages', () => void exportFile('pdf'))}
          {musescore && item('Open in MuseScore', '', () => void openInMuseScore())}
          <div className="menu-label">Transcription</div>
          {item('Result JSON', '.json', () => void exportFile('json'))}
          {item('Notes audio', '.wav · synthesized', () => void exportFile('wav'))}
        </div>
      )}
    </div>
  );
}
