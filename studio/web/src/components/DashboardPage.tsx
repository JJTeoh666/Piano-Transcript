import { useEffect, useRef } from 'react';
import { mount as mountColab } from '../dashboard/colab.js';
import { mount as mountModels } from '../dashboard/models.js';
import { COLAB_HTML, MODELS_HTML, TRAINING_HTML } from '../dashboard/pages';
import { mount as mountTraining } from '../dashboard/training.js';
import '../dashboard/dashboard.css';
import { useStore, type Section } from '../lib/store';

type Mount = (options?: Record<string, unknown>) => () => void;

const PAGES: Record<Exclude<Section, 'studio'>, { html: string; mount: Mount; className: string }> = {
  training: { html: TRAINING_HTML, mount: mountTraining as Mount, className: '' },
  benchmarks: { html: TRAINING_HTML, mount: mountTraining as Mount, className: '' },
  models: { html: MODELS_HTML, mount: mountModels as Mount, className: '' },
  colab: { html: COLAB_HTML, mount: mountColab as Mount, className: 'colab-page' },
};

/** One dashboard section: the moved page markup plus its script, unmounted cleanly on leave. */
export function DashboardPage({ section }: { section: Exclude<Section, 'studio'> }) {
  const ref = useRef<HTMLDivElement>(null);
  const page = PAGES[section];
  const sharedTraining = section === 'training' || section === 'benchmarks';

  useEffect(() => {
    const root = ref.current!;
    root.innerHTML = page.html;
    const dispose = page.mount({
      view: section === 'benchmarks' ? 'benchmark' : 'history',
      onView: (view: string) => useStore.setState({ section: view === 'benchmark' ? 'benchmarks' : 'training' }),
    });
    return () => {
      dispose();
      root.innerHTML = '';
    };
    // The training page switches its own history/benchmark views; remount only when the page changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sharedTraining ? 'training' : section]);

  useEffect(() => {
    if (!sharedTraining) return;
    const button = document.getElementById(section === 'benchmarks' ? 'benchmarkTab' : 'historyTab');
    if (button && button.getAttribute('aria-pressed') !== 'true') button.click();
  }, [section, sharedTraining]);

  return <div className={`dash ${page.className}`} ref={ref} />;
}
