import { useEffect } from 'react';
import { chooseModelFile, loadModelDetails, setAnalysis, setModel, transcribe, useStore } from '../lib/store';
import * as I from './Icons';
import { NumberInput, Toggle } from './SheetPanel';

export function AnalysisDrawer() {
  const open = useStore((s) => s.analysisOpen);
  const models = useStore((s) => s.models);
  const model = useStore((s) => s.model);
  const analysis = useStore((s) => s.prefs!.analysis);
  const choices = useStore((s) => s.choices!);
  const capabilities = useStore((s) => s.capabilities);
  const details = useStore((s) => (s.model ? s.modelDetails[s.model] : undefined));
  const recording = useStore((s) => s.recording);
  const own = useStore((s) => s.results.own);

  useEffect(() => {
    if (open) void loadModelDetails(model);
  }, [open, model]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && useStore.setState({ analysisOpen: false });
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  if (!open) return null;
  const close = () => useStore.setState({ analysisOpen: false });
  const info = details && 'frame' in details ? details : null;
  return (
    <div className="drawer-backdrop" onMouseDown={(e) => e.target === e.currentTarget && close()}>
      <aside className="drawer" role="dialog" aria-label="Analysis settings">
        <div className="drawer-head">
          <h2>Analysis</h2>
          <button className="icon-btn" onClick={close} title="Close (Esc)"><I.Close /></button>
        </div>
        <div className="drawer-body">
          <section className="group">
            <h3>Model</h3>
            <div className="row">
              <select className="grow" value={model ?? ''} onChange={(e) => setModel(e.target.value)}>
                {models.map((m) => <option key={m.path} value={m.path}>{m.name.replace(/\.pt$/, '')} · {m.size_mb} MB</option>)}
              </select>
              <button className="btn" onClick={() => void chooseModelFile()}>Browse…</button>
            </div>
            <p className="muted small">
              {details === undefined && 'Reading the model…'}
              {details && 'error' in details && details.error}
              {info && (
                <>
                  {info.version && <>Version {info.version} · </>}
                  {info.pitch_dependent ? 'Pitch-dependent thresholds: ' : 'Thresholds '}
                  {info.pitch_dependent
                    ? info.registers.map((r) => `${r.name} ${r.frame}/${r.onset}/${r.offset}`).join(' · ')
                    : `${info.frame} / ${info.onset} / ${info.offset}`}
                </>
              )}
            </p>
          </section>
          <section className="group">
            <h3>Thresholds</h3>
            <Toggle label="Use the model's thresholds" hint="Turn off to set frame / onset / offset yourself"
              checked={analysis.use_model_thresholds} onChange={(v) => setAnalysis({ use_model_thresholds: v })} />
            {!analysis.use_model_thresholds && (
              <div className="threshold-grid">
                {(['frame', 'onset', 'offset'] as const).map((head) => (
                  <label key={head} className="field">
                    <span className="field-label">{head[0].toUpperCase() + head.slice(1)}</span>
                    <input type="range" min={0.05} max={0.95} step={0.01} value={analysis[head]}
                      onChange={(e) => setAnalysis({ [head]: Number(e.target.value) })} />
                    <span className="value">{analysis[head].toFixed(2)}</span>
                  </label>
                ))}
              </div>
            )}
          </section>
          <section className="group">
            <h3>Long recordings</h3>
            <label className="field">
              <span className="field-label">Overlap</span>
              <div className="segmented small">
                {choices.overlap_seconds.map((value) => (
                  <button key={value} className={analysis.overlap === value ? 'on' : ''} onClick={() => setAnalysis({ overlap: value })}>{value} s</button>
                ))}
              </div>
            </label>
            <label className="field">
              <span className="field-label">Overlap method</span>
              <select value={analysis.overlap_blend} onChange={(e) => setAnalysis({ overlap_blend: e.target.value })}>
                {choices.overlap_methods.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
              </select>
            </label>
            <Toggle label="Boost quiet sections" hint="Normalize quiet passages before analysis"
              checked={analysis.normalize_quiet} onChange={(v) => setAnalysis({ normalize_quiet: v })} />
            {analysis.normalize_quiet && (
              <Toggle label="Correct velocities" hint="Undo the boost in the note velocities"
                checked={analysis.compensate_velocity} onChange={(v) => setAnalysis({ compensate_velocity: v })} />
            )}
          </section>
          <section className="group">
            <h3>Device</h3>
            <div className="segmented small">
              {choices.devices.map((device) => (
                <button key={device} className={analysis.device === device ? 'on' : ''}
                  disabled={device === 'cuda' && capabilities?.cuda === false}
                  onClick={() => setAnalysis({ device })}>
                  {device === 'auto' ? 'Auto' : device.toUpperCase()}
                </button>
              ))}
            </div>
            <p className="muted small">{capabilities?.cuda ? 'A CUDA GPU is available.' : capabilities ? 'No CUDA GPU found; the CPU is used.' : 'Checking for a GPU…'}</p>
          </section>
          {own && (
            <section className="group">
              <h3>Current result</h3>
              <p className="muted small">
                {own.summary.model} · {own.summary.thresholds}
                {own.summary.overlap !== null && ` · overlap ${own.summary.overlap} s`}
                {own.summary.analysis_seconds && ` · ${own.summary.analysis_seconds.toFixed(1)} s analysis`}
              </p>
            </section>
          )}
        </div>
        <div className="drawer-foot">
          <button className="btn primary block" disabled={!recording || !model} onClick={() => void transcribe()}>
            <I.Sparkle /> {own ? 'Transcribe again' : 'Transcribe'}
          </button>
          {!recording && <p className="muted small center">Open a recording to transcribe.</p>}
        </div>
      </aside>
    </div>
  );
}

export { NumberInput };
