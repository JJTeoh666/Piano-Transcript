import { useEffect, useRef, useState } from 'react';
import { player } from '../audio/player';
import { RollEngine } from '../roll/engine';
import { SheetEngine } from '../sheet/engine';
import { setView, transcribe, useStore, type Tab } from '../lib/store';
import * as I from './Icons';
import { SheetPanel } from './SheetPanel';
import { ChordsTable, NotesTable } from './Tables';

const TABS: { id: Tab; label: string; icon: (p: { size?: number }) => React.JSX.Element }[] = [
  { id: 'sheet', label: 'Sheet', icon: I.Score },
  { id: 'roll', label: 'Piano roll', icon: I.Roll },
  { id: 'notes', label: 'Notes', icon: I.List },
  { id: 'chords', label: 'Chords', icon: I.Chords },
];

export function Workspace() {
  const tab = useStore((s) => s.tab);
  const panel = useStore((s) => s.prefs?.view.panel ?? true);
  const hasResult = useStore((s) => !!s.results[s.kind]);
  return (
    <div className="workspace">
      <div className="center">
        <nav className="tabs">
          {TABS.map(({ id, label, icon: Icon }, index) => (
            <button key={id} className={`tab ${tab === id ? 'on' : ''}`} onClick={() => useStore.setState({ tab: id })} title={`${label} (${index + 1})`}>
              <Icon size={16} /> {label}
            </button>
          ))}
          <div className="spacer" />
          {tab === 'sheet' && hasResult && (
            <button className={`icon-btn ${panel ? 'active' : ''}`} title="Sheet settings" onClick={() => setView({ panel: !panel })}>
              <I.Panel />
            </button>
          )}
        </nav>
        <div className="tab-body">
          <div className={`tab-pane ${tab === 'sheet' ? '' : 'hidden'}`}>
            {/* Without the panel the sheet keeps its width and the panel's side stays empty. */}
            <SheetTab reserve={!(tab === 'sheet' && panel && hasResult)} />
          </div>
          <div className={`tab-pane ${tab === 'roll' ? '' : 'hidden'}`}><RollTab active={tab === 'roll'} /></div>
          {tab === 'notes' && <div className="tab-pane"><NotesTable /></div>}
          {tab === 'chords' && <div className="tab-pane"><ChordsTable /></div>}
        </div>
      </div>
      {tab === 'sheet' && panel && hasResult && <SheetPanel />}
    </div>
  );
}

function EmptyResult({ what }: { what: string }) {
  const analysing = useStore((s) => Object.values(s.jobs).some((j) => j.name === 'transcribe' || j.name === 'bytedance'));
  return (
    <div className="empty-state">
      <I.Sparkle size={34} />
      <h3>{analysing ? 'Listening to the recording…' : `Transcribe the recording to see the ${what}`}</h3>
      {!analysing && <button className="btn primary" onClick={() => void transcribe()}><I.Sparkle /> Transcribe</button>}
    </div>
  );
}

function SheetTab({ reserve }: { reserve: boolean }) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const pagesRef = useRef<HTMLDivElement>(null);
  const overlayRef = useRef<HTMLDivElement>(null);
  const cursorRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<SheetEngine | null>(null);
  const slot = useStore((s) => s.sheets[s.kind]);
  const hasResult = useStore((s) => !!s.results[s.kind]);
  const view = useStore((s) => s.prefs!.view);
  const [status, setStatus] = useState<{ rendering: boolean; pages: number; error?: string }>({ rendering: false, pages: 0 });

  useEffect(() => {
    const engine = new SheetEngine(scrollRef.current!, pagesRef.current!, cursorRef.current!, overlayRef.current!, {
      onSeek: (seconds) => player.seek(seconds),
      onStatus: setStatus,
    });
    engineRef.current = engine;
    (window as any).__sheet = engine; // debugging handle
    const off = player.onTick((seconds, playing) => engine.update(seconds, playing));
    return () => {
      off();
      engine.destroy();
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    engineRef.current?.setScore(hasResult ? slot.data : null);
  }, [slot.data, hasResult]);
  useEffect(() => engineRef.current?.setZoom(view.zoom), [view.zoom]);
  useEffect(() => engineRef.current?.setNoteNames(view.note_names), [view.note_names]);

  const onWheel = (event: React.WheelEvent) => {
    if (!event.ctrlKey) return;
    event.preventDefault();
    setView({ zoom: Math.max(50, Math.min(200, view.zoom + (event.deltaY < 0 ? 10 : -10))) });
  };

  const busy = slot.building || status.rendering;
  return (
    <div className="sheet-tab">
      {hasResult && (slot.summary || slot.data) && (
        <div className="sheet-info">
          <span className="sheet-summary" title={slot.summary}>{slot.summary}</span>
          {slot.data && <span className="muted">{slot.data.notes} notes{slot.data.dropped ? ` · ${slot.data.dropped} too short` : ''}</span>}
        </div>
      )}
      <div className={`sheet-scroll ${reserve ? 'reserve-panel' : ''}`} ref={scrollRef} onWheel={onWheel}>
        <div className={`sheet-stage ${view.pedal_marks ? '' : 'hide-pedals'}`}>
          <div className="sheet-pages" ref={pagesRef} />
          <div className="sheet-overlay" ref={overlayRef} />
          <div className="sheet-cursor" ref={cursorRef} />
        </div>
        {!hasResult && <EmptyResult what="sheet music" />}
        {hasResult && !slot.data && !slot.error && <div className="sheet-loading"><div className="spinner" /> Writing the score…</div>}
      </div>
      {(slot.error || status.error) && <div className="sheet-error"><I.Info size={16} /> {slot.error ?? status.error}</div>}
      {busy && slot.data && <div className="sheet-busy"><div className="spinner small" /> Updating</div>}
      {hasResult && (
        <div className="zoom-float">
          <button className="icon-btn" title="Zoom out (Ctrl −)" onClick={() => setView({ zoom: Math.max(50, view.zoom - 10) })}><I.Minus /></button>
          <button className="zoom-value" title="Reset zoom" onClick={() => setView({ zoom: 100 })}>{view.zoom}%</button>
          <button className="icon-btn" title="Zoom in (Ctrl +)" onClick={() => setView({ zoom: Math.min(200, view.zoom + 10) })}><I.Plus /></button>
        </div>
      )}
    </div>
  );
}

function RollTab({ active }: { active: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const engineRef = useRef<RollEngine | null>(null);
  const result = useStore((s) => s.results[s.kind]);
  const recording = useStore((s) => s.recording);
  const theme = useStore((s) => s.prefs?.theme);
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null);

  useEffect(() => {
    const engine = new RollEngine(canvasRef.current!, overlayRef.current!, { onSeek: (s) => player.seek(s), onHover: setHover });
    engineRef.current = engine;
    const off = player.onTick((seconds, playing) => engine.update(seconds, playing));
    return () => {
      off();
      engine.destroy();
    };
  }, []);

  useEffect(() => {
    engineRef.current?.setData({
      notes: result?.notes ?? null, chords: result?.chords ?? [], pedals: result?.pedals ?? [],
      envelope: recording?.envelope ?? null, duration: recording?.duration ?? result?.duration ?? 0,
    });
  }, [result, recording]);
  useEffect(() => engineRef.current?.refreshTheme(), [theme]);
  useEffect(() => {
    if (active) engineRef.current?.refreshTheme();
  }, [active]);

  return (
    <div className="roll-tab">
      <div className="roll-canvas">
        <canvas ref={canvasRef} />
        <canvas ref={overlayRef} className="roll-overlay" />
        {hover && <div className="tooltip" style={{ transform: `translate(${hover.x + 14}px, ${hover.y + 12}px)` }}>{hover.text}</div>}
      </div>
      <div className="roll-tools">
        <span className="legend"><i className="viridis" /> confidence</span>
        <span className="muted small">Scroll to move · Ctrl + scroll to zoom · drag to pan · click to seek</span>
        <div className="spacer" />
        <button className="icon-btn" title="Zoom out" onClick={() => engineRef.current?.zoom(1.5)}><I.Minus /></button>
        <button className="icon-btn" title="Zoom in" onClick={() => engineRef.current?.zoom(1 / 1.5, player.position())}><I.Plus /></button>
        <button className="icon-btn" title="Show everything" onClick={() => engineRef.current?.fit()}><I.Fit /></button>
      </div>
      {!result && <div className="roll-empty muted">Transcribe to see the notes. The waveform is shown above.</div>}
    </div>
  );
}
