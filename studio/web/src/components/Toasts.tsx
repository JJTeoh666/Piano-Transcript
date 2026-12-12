import { dismissToast, reveal, useStore } from '../lib/store';
import * as I from './Icons';

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  return (
    <div className="toasts" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.tone}`}>
          {t.tone === 'error' ? <I.Info size={16} /> : t.tone === 'success' ? <I.Check size={16} /> : <I.Info size={16} />}
          <span className="toast-text">{t.text}</span>
          {t.path && <button className="link" onClick={() => reveal(t.path!)}>Show</button>}
          <button className="icon-btn tiny" onClick={() => dismissToast(t.id)} title="Dismiss"><I.Close size={13} /></button>
        </div>
      ))}
    </div>
  );
}
