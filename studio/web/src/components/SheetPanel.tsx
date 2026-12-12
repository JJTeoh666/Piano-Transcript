import { autoDetect, savePrefs, scaleTempo, setView, shiftDownbeat, updateSheet, useStore } from '../lib/store';
import type { SheetSettings } from '../lib/types';
import * as I from './Icons';

export function SheetPanel() {
  const kind = useStore((s) => s.kind);
  const slot = useStore((s) => s.sheets[s.kind]);
  const choices = useStore((s) => s.choices!);
  const prefs = useStore((s) => s.prefs!);
  const capabilities = useStore((s) => s.capabilities);
  const refining = useStore((s) => Object.values(s.jobs).some((j) => j.name === 'beats'));
  const settings = slot.settings;
  const set = (changes: Partial<SheetSettings>, delay?: number) => updateSheet(changes, kind, delay);

  return (
    <aside className="panel">
      <div className="panel-head">
        <h2>Sheet</h2>
        <button className="btn small" onClick={() => void autoDetect(kind)} disabled={refining} title="Detect tempo, meter, key and bar lines again">
          <I.Wand size={15} /> Auto-detect
        </button>
      </div>
      {!settings ? (
        <div className="panel-body"><p className="muted">Detecting tempo and key…</p></div>
      ) : (
        <div className="panel-body">
          <Group title="Tempo & bars">
            <Field label="Tempo">
              <div className="row tight">
                <NumberInput value={settings.bpm} min={20} max={300} step={0.1} suffix="BPM" onCommit={(bpm) => set({ bpm }, 0)} />
                <button className="chip" title="Halve the tempo (fewer, longer beats)" onClick={() => scaleTempo(0.5)}>÷2</button>
                <button className="chip" title="Double the tempo" onClick={() => scaleTempo(2)}>×2</button>
              </div>
            </Field>
            <Field label="Meter">
              <select value={settings.time} onChange={(e) => set({ time: e.target.value }, 0)}>
                {choices.times.map((t) => <option key={t}>{t}</option>)}
              </select>
            </Field>
            <Field label="First bar line">
              <div className="row tight">
                <NumberInput value={settings.offset} min={-60} max={3600} step={0.01} suffix="s" onCommit={(offset) => set({ offset }, 0)} />
                <button className="chip" title="Move bar lines one beat earlier" onClick={() => void shiftDownbeat(-1)}>−1 beat</button>
                <button className="chip" title="Move bar lines one beat later" onClick={() => void shiftDownbeat(1)}>+1 beat</button>
              </div>
            </Field>
            <Toggle label="Follow the played tempo" hint="Bar lines follow rubato instead of a fixed tempo"
              checked={settings.follow_beats} onChange={(v) => set({ follow_beats: v }, 0)} />
            <Field label="Beat refit" hint="Refine beats from the notes before snapping">
              <select value={settings.refit} onChange={(e) => set({ refit: e.target.value }, 0)}>
                {choices.refits.map((r) => <option key={r.value} value={r.value}>{r.label}</option>)}
              </select>
            </Field>
          </Group>
          <Group title="Notation">
            <Field label="Key">
              <select value={settings.key} onChange={(e) => set({ key: e.target.value }, 0)}>
                {choices.keys.map((k) => <option key={k}>{k}</option>)}
              </select>
            </Field>
            <Field label="Rhythm grid">
              <select value={settings.grid} onChange={(e) => set({ grid: e.target.value }, 0)}>
                {choices.grids.map((g) => <option key={g}>{g}</option>)}
              </select>
            </Field>
            <Field label="Hand split" hint="Lowest note for the right hand when hands are not detected">
              <select value={settings.split} onChange={(e) => set({ split: Number(e.target.value) }, 0)}>
                {choices.splits.map((s) => <option key={s.value} value={s.value}>{s.label}</option>)}
              </select>
            </Field>
            <Field label="Shortest note">
              <NumberInput value={settings.min_note_ms} min={0} max={1000} step={5} suffix="ms" onCommit={(min_note_ms) => set({ min_note_ms }, 0)} />
            </Field>
            <Toggle label="Simplify under the pedal" hint="Write notes until the next note in the hand"
              checked={settings.pedal_simplify} onChange={(v) => set({ pedal_simplify: v }, 0)} />
            <Field label="Title">
              <input type="text" defaultValue={settings.title} placeholder="From the file name" key={kind}
                onBlur={(e) => set({ title: e.target.value }, 0)}
                onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()} />
            </Field>
          </Group>
          <Group title="Detection">
            <Toggle label="Beat This!" hint={capabilities?.beat_this === false ? 'Not installed' : 'Neural beats and bar lines from the recording'}
              checked={prefs.sheet.beat_this} disabled={capabilities?.beat_this === false}
              onChange={(v) => savePrefs({ sheet: { beat_this: v } })} />
            <Toggle label="PM2S" hint={capabilities?.pm2s === false ? 'Not installed' : 'Key signature and hands from the notes'}
              checked={prefs.sheet.pm2s} disabled={capabilities?.pm2s === false}
              onChange={(v) => savePrefs({ sheet: { pm2s: v } })} />
            <Field label="Tempo constraint" hint="0 off · 1 default · 2 strict">
              <NumberInput value={settings.constraint_weight} min={0} max={20} step={0.1} onCommit={(constraint_weight) => set({ constraint_weight }, 0)} />
            </Field>
            {refining && <p className="muted small"><span className="spinner small inline" /> Refining beats…</p>}
            <p className="muted small">Detection options apply on Auto-detect.</p>
          </Group>
          <Group title="Display">
            <Toggle label="Note names" checked={prefs.view.note_names} onChange={(v) => setView({ note_names: v })} />
            <Toggle label="Pedal marks" checked={prefs.view.pedal_marks} onChange={(v) => setView({ pedal_marks: v })} />
            <Toggle label="Dynamics in PDF" hint="PDF export only" checked={prefs.view.dynamics} onChange={(v) => setView({ dynamics: v })} />
          </Group>
        </div>
      )}
    </aside>
  );
}

function Group({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="group">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="field">
      <span className="field-label" title={hint}>{label}</span>
      {children}
    </label>
  );
}

export function Toggle({ label, hint, checked, disabled, onChange }: {
  label: string; hint?: string; checked: boolean; disabled?: boolean; onChange: (value: boolean) => void;
}) {
  return (
    <label className={`toggle ${disabled ? 'disabled' : ''}`}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="switch" aria-hidden="true" />
      <span className="toggle-text">
        <span>{label}</span>
        {hint && <span className="muted small">{hint}</span>}
      </span>
    </label>
  );
}

export function NumberInput({ value, min, max, step, suffix, onCommit }: {
  value: number; min: number; max: number; step: number; suffix?: string; onCommit: (value: number) => void;
}) {
  const decimals = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  const commit = (input: HTMLInputElement) => {
    const number = Number(input.value);
    if (!Number.isFinite(number)) {
      input.value = value.toFixed(decimals);
      return;
    }
    const clamped = Math.max(min, Math.min(max, number));
    input.value = clamped.toFixed(decimals);
    if (Math.abs(clamped - value) > 1e-9) onCommit(clamped);
  };
  return (
    <span className="number">
      <input type="number" key={value} defaultValue={value.toFixed(decimals)} min={min} max={max} step={step}
        onBlur={(e) => commit(e.target)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') commit(e.target as HTMLInputElement);
        }} />
      {suffix && <span className="suffix">{suffix}</span>}
    </span>
  );
}
