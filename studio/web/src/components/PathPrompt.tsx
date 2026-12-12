import { useEffect, useRef } from 'react';
import { answerPath, useStore } from '../lib/store';

const TITLES: Record<string, string> = {
  open: 'Open a recording or result', audio: 'Open a WAV recording', json: 'Open a result JSON', model: 'Choose a model checkpoint',
};

/** Fallback when the app runs in a plain browser (no native file dialogs): type or paste a path. */
export function PathPrompt() {
  const prompt = useStore((s) => s.pathPrompt);
  const inputRef = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (prompt) setTimeout(() => inputRef.current?.focus(), 0);
  }, [prompt]);
  if (!prompt) return null;
  const saving = prompt.kind.startsWith('save-');
  const title = saving ? `Save ${prompt.kind.slice(5).toUpperCase()} as` : TITLES[prompt.kind] ?? 'Choose a file';
  return (
    <div className="drawer-backdrop center" onMouseDown={(e) => e.target === e.currentTarget && answerPath(null)}>
      <form className="dialog" onSubmit={(e) => {
        e.preventDefault();
        answerPath(inputRef.current!.value);
      }}>
        <h2>{title}</h2>
        <p className="muted small">File dialogs are available in the app window. Here, paste the full path.</p>
        <input ref={inputRef} type="text" placeholder={saving ? 'C:\\Users\\…\\score.musicxml' : 'C:\\…\\recording.wav'}
          onKeyDown={(e) => e.key === 'Escape' && answerPath(null)} />
        <div className="row end">
          <button type="button" className="btn" onClick={() => answerPath(null)}>Cancel</button>
          <button type="submit" className="btn primary">{saving ? 'Save' : 'Open'}</button>
        </div>
      </form>
    </div>
  );
}
