import { useEffect, useState } from 'react';
import { chooseModelFile, forgetRecent, openFile, openPath, setModel, toast, useStore } from '../lib/store';
import * as I from './Icons';

export function Home() {
  const recent = useStore((s) => s.prefs?.recent ?? []);
  const dialogs = useStore((s) => s.dialogs);
  const [over, setOver] = useState(false);

  useEffect(() => {
    let depth = 0;
    const enter = (event: DragEvent) => {
      event.preventDefault();
      depth++;
      setOver(true);
    };
    const leave = () => {
      depth = Math.max(0, depth - 1);
      if (!depth) setOver(false);
    };
    const over = (event: DragEvent) => event.preventDefault();
    const drop = (event: DragEvent) => {
      event.preventDefault();
      depth = 0;
      setOver(false);
      if (!dialogs) toast('Dropping files works in the app window. Use Open instead.');
    };
    window.addEventListener('dragenter', enter);
    window.addEventListener('dragleave', leave);
    window.addEventListener('dragover', over);
    window.addEventListener('drop', drop);
    return () => {
      window.removeEventListener('dragenter', enter);
      window.removeEventListener('dragleave', leave);
      window.removeEventListener('dragover', over);
      window.removeEventListener('drop', drop);
    };
  }, [dialogs]);

  return (
    <div className="home">
      <section className={`drop ${over ? 'over' : ''}`}>
        <div className="drop-art" aria-hidden="true">
          <I.Piano size={40} />
        </div>
        <h1>Turn a piano recording into sheet music</h1>
        <p className="muted">Drop a WAV recording or a saved result here, or choose a file.</p>
        <div className="drop-actions">
          <button className="btn primary large" onClick={() => void openFile('audio')}><I.Wave /> Open recording</button>
          <button className="btn large" onClick={() => void openFile('json')}><I.File /> Open result</button>
        </div>
        <p className="hint">16-bit PCM WAV · or a result JSON saved by this app or an earlier version</p>
      </section>
      <div className="home-grid">
        <section className="card">
          <h2>Recent</h2>
          {recent.length === 0 && <p className="muted empty">Files you open will appear here.</p>}
          <ul className="recent">
            {recent.map((item) => (
              <li key={item.path}>
                <button className="recent-item" onClick={() => void openPath(item.path)} title={item.path}>
                  {item.kind === 'audio' ? <I.Wave /> : <I.File />}
                  <span className="recent-name">{item.name}</span>
                  <span className="recent-path muted">{item.path.replace(/[\\/][^\\/]*$/, '')}</span>
                </button>
                <button className="icon-btn tiny" title="Remove from list" onClick={() => void forgetRecent(item.path)}>
                  <I.Close size={13} />
                </button>
              </li>
            ))}
          </ul>
        </section>
        <ModelCard />
      </div>
    </div>
  );
}

export function ModelCard() {
  const models = useStore((s) => s.models);
  const model = useStore((s) => s.model);
  const capabilities = useStore((s) => s.capabilities);
  const chosen = models.find((m) => m.path === model);
  const status: [string, boolean | undefined][] = [
    ['GPU (CUDA)', capabilities?.cuda], ['ByteDance', capabilities?.bytedance], ['Beat This!', capabilities?.beat_this],
    ['PM2S', capabilities?.pm2s], ['MuseScore', capabilities?.musescore],
  ];
  return (
    <section className="card">
      <h2>Transcription model</h2>
      <div className="row">
        <select value={model ?? ''} onChange={(e) => setModel(e.target.value)} className="grow">
          {models.map((m) => (
            <option key={m.path} value={m.path}>{m.name.replace(/\.pt$/, '')} · {m.size_mb} MB</option>
          ))}
          {model && !chosen && <option value={model}>{model}</option>}
        </select>
        <button className="btn" onClick={() => void chooseModelFile()}>Browse…</button>
      </div>
      <p className="muted small">The newest model is chosen by default. Analysis settings are under <I.Sliders size={13} /> in the top bar.</p>
      <div className="status-row">
        {status.map(([label, on]) => (
          <span key={label} className={`status ${on === undefined ? 'pending' : on ? 'ok' : 'off'}`}>
            <i />{label}
          </span>
        ))}
      </div>
    </section>
  );
}
