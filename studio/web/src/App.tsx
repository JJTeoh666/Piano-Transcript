import { useEffect } from 'react';
import { player } from './audio/player';
import { AnalysisDrawer } from './components/AnalysisDrawer';
import { DashboardPage } from './components/DashboardPage';
import { NavRail } from './components/NavRail';
import { Home } from './components/Home';
import { PathPrompt } from './components/PathPrompt';
import { Toasts } from './components/Toasts';
import { TopBar } from './components/TopBar';
import { Transport } from './components/Transport';
import { Workspace } from './components/Workspace';
import { exportFile, openFile, setView, useStore, type Tab } from './lib/store';

const TABS: Tab[] = ['sheet', 'roll', 'notes', 'chords'];

function typing(target: EventTarget | null) {
  const element = target as HTMLElement | null;
  if (!element) return false;
  const tag = element.tagName;
  return tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || element.isContentEditable;
}

export function App() {
  const ready = useStore((s) => s.ready);
  const bootError = useStore((s) => s.bootError);
  const connected = useStore((s) => s.connected);
  const hasFile = useStore((s) => !!s.recording || Object.keys(s.results).length > 0);
  const section = useStore((s) => s.section);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const ctrl = event.ctrlKey || event.metaKey;
      if (useStore.getState().section !== 'studio' && ctrl) return;
      if (ctrl && event.key.toLowerCase() === 'o') {
        event.preventDefault();
        void openFile();
        return;
      }
      if (ctrl && event.key.toLowerCase() === 'e') {
        event.preventDefault();
        void exportFile('musicxml');
        return;
      }
      if (ctrl && (event.key === '=' || event.key === '+' || event.key === '-')) {
        event.preventDefault();
        const zoom = useStore.getState().prefs?.view.zoom ?? 100;
        setView({ zoom: Math.max(50, Math.min(200, zoom + (event.key === '-' ? -10 : 10))) });
        return;
      }
      if (typing(event.target) || ctrl || event.altKey || useStore.getState().section !== 'studio') return;
      if (event.code === 'Space') {
        event.preventDefault();
        player.toggle();
      } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        event.preventDefault();
        const step = event.shiftKey ? 1 : 5;
        player.seek(player.position() + (event.key === 'ArrowLeft' ? -step : step));
      } else if (event.key === 'Home') {
        player.seek(0);
      } else if (/^[1-4]$/.test(event.key) && hasFile) {
        useStore.setState({ tab: TABS[Number(event.key) - 1] });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [hasFile]);

  if (bootError) {
    return (
      <div className="boot">
        <div className="boot-card">
          <div className="brand-mark large" />
          <h1>Piano Notes Studio could not start</h1>
          <p>{bootError}</p>
          <p className="muted">Close this window and open the app again.</p>
        </div>
      </div>
    );
  }
  if (!ready) {
    return (
      <div className="boot">
        <div className="boot-card">
          <div className="brand-mark large pulse" />
          <p className="muted">Starting Piano Notes Studio…</p>
        </div>
      </div>
    );
  }
  return (
    <div className="app">
      <TopBar />
      {!connected && <div className="offline">Reconnecting to the engine…</div>}
      <div className="body">
        <NavRail />
        <main className="main">
          {/* The studio stays mounted while a dashboard page is open, so the engraved sheet is kept. */}
          <div className={`section ${section === 'studio' ? '' : 'hidden'}`}>{hasFile ? <Workspace /> : <Home />}</div>
          {section !== 'studio' && <div className="section"><DashboardPage section={section} /></div>}
        </main>
      </div>
      {hasFile && section === 'studio' && <Transport />}
      <AnalysisDrawer />
      <PathPrompt />
      <Toasts />
    </div>
  );
}
