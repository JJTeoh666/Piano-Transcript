import { useEffect, useRef, useState } from 'react';
import { player, type PlayerState } from '../audio/player';
import { setSource, setView, useStore } from '../lib/store';
import { formatTime } from '../lib/timing';
import type { Envelope } from '../lib/types';
import * as I from './Icons';

export function Transport() {
  const [state, setState] = useState<PlayerState>(player.state);
  const source = useStore((s) => s.source);
  const recording = useStore((s) => s.recording);
  const result = useStore((s) => s.results[s.kind]);
  const rendered = useStore((s) => !!s.rendered[s.kind]);
  const rendering = useStore((s) => Object.values(s.jobs).some((j) => j.name === 'render'));
  const view = useStore((s) => s.prefs!.view);
  const timeRef = useRef<HTMLSpanElement>(null);
  const nowRef = useRef<HTMLSpanElement>(null);

  useEffect(() => player.subscribe(setState), []);

  useEffect(() => {
    let lastText = '';
    return player.onTick((seconds) => {
      if (timeRef.current) timeRef.current.textContent = formatTime(seconds);
      let text = '';
      if (result) {
        const names: string[] = [];
        const { start, end, name, pitch } = result.notes;
        for (let i = 0; i < start.length && start[i] <= seconds; i++) {
          if (end[i] > seconds) names.push(name[i] || String(pitch[i]));
        }
        const chord = result.chords.find((c) => c.start <= seconds && seconds < c.end);
        text = names.slice(0, 8).join(' ') + (names.length > 8 ? ' …' : '') + (chord ? `   ·   ${chord.name}` : '');
      }
      if (text !== lastText && nowRef.current) {
        lastText = text;
        nowRef.current.textContent = text || '—';
      }
    });
  }, [result]);

  const duration = state.duration || player.duration;
  const notesLabel = !result ? 'Detected notes' : rendered ? 'Detected notes' : rendering ? 'Preparing notes…' : 'Detected notes';
  const canPlay = !!state.url && !state.loading;
  return (
    <footer className="transport">
      <div className="transport-buttons">
        <button className="icon-btn" title="Back 5 s (←)" onClick={() => player.seek(player.position() - 5)}><I.Back /></button>
        <button className="play" title={state.playing ? 'Pause (Space)' : 'Play (Space)'} disabled={!canPlay} onClick={() => player.toggle()}>
          {state.loading ? <span className="spinner small light" /> : state.playing ? <I.Pause size={20} /> : <I.Play size={20} />}
        </button>
        <button className="icon-btn" title="Forward 5 s (→)" onClick={() => player.seek(player.position() + 5)}><I.Forward /></button>
      </div>
      <div className="transport-time">
        <span ref={timeRef} className="time-now">0:00.0</span>
        <span className="muted"> / {formatTime(duration)}</span>
      </div>
      <div className="transport-seek">
        <SeekBar envelope={recording?.envelope ?? null} duration={duration} />
        <div className="now-playing"><span className="muted">Now</span> <span ref={nowRef}>—</span></div>
      </div>
      <div className="segmented small" title="What you hear">
        <button className={source === 'notes' ? 'on' : ''} disabled={!result} onClick={() => setSource('notes')}>
          {rendering && !rendered && result ? <span className="spinner tiny" /> : <I.Piano size={14} />} {notesLabel}
        </button>
        <button className={source === 'recording' ? 'on' : ''} disabled={!recording} onClick={() => setSource('recording')}>
          <I.Wave size={14} /> Recording
        </button>
      </div>
      <div className="volume">
        <I.Volume size={17} />
        <input type="range" min={0} max={100} value={view.volume} title={`Volume ${view.volume}%`}
          onChange={(e) => setView({ volume: Number(e.target.value) })} />
        <select value={view.gain} title="Boost quiet recordings" onChange={(e) => setView({ gain: Number(e.target.value) })}>
          {[0, 3, 6, 9, 12, 18, 24].map((db) => <option key={db} value={db}>+{db} dB</option>)}
        </select>
      </div>
      {state.error && <span className="transport-error" title={state.error}><I.Info size={15} /></span>}
    </footer>
  );
}

function SeekBar({ envelope, duration }: { envelope: Envelope | null; duration: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const headRef = useRef<HTMLDivElement>(null);
  const fillRef = useRef<HTMLDivElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const theme = useStore((s) => s.prefs?.theme);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const draw = () => {
      const box = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.round(box.width * ratio);
      canvas.height = Math.round(box.height * ratio);
      const ctx = canvas.getContext('2d')!;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, box.width, box.height);
      const color = getComputedStyle(document.documentElement).getPropertyValue('--wave').trim();
      const mid = box.height / 2;
      if (!envelope || !duration) {
        ctx.fillStyle = color;
        ctx.fillRect(0, mid - 1, box.width, 2);
        return;
      }
      const columns = Math.floor(box.width / 3);
      const peaks = new Float32Array(columns);
      envelope.times.forEach((t, i) => {
        const column = Math.min(columns - 1, Math.floor((t / duration) * columns));
        peaks[column] = Math.max(peaks[column], envelope.peaks[i]);
      });
      let max = 0.0001;
      for (const p of peaks) max = Math.max(max, p);
      ctx.fillStyle = color;
      for (let c = 0; c < columns; c++) {
        const h = Math.max(1.5, (peaks[c] / max) * (box.height - 4));
        ctx.fillRect(c * 3, mid - h / 2, 2, h);
      }
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [envelope, duration, theme]);

  useEffect(() => player.onTick((seconds) => {
    const fraction = duration ? Math.min(1, seconds / duration) : 0;
    if (headRef.current) headRef.current.style.left = `${fraction * 100}%`;
    if (fillRef.current) fillRef.current.style.width = `${fraction * 100}%`;
  }), [duration]);

  const seekAt = (clientX: number) => {
    const box = wrapRef.current!.getBoundingClientRect();
    player.seek(Math.max(0, Math.min(1, (clientX - box.left) / box.width)) * duration);
  };

  return (
    <div className="seek" ref={wrapRef}
      onPointerDown={(e) => {
        (e.target as HTMLElement).setPointerCapture(e.pointerId);
        seekAt(e.clientX);
      }}
      onPointerMove={(e) => {
        if (e.buttons & 1) seekAt(e.clientX);
      }}>
      <canvas ref={canvasRef} />
      <div className="seek-fill" ref={fillRef} />
      <div className="seek-head" ref={headRef} />
    </div>
  );
}
