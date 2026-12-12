import { player } from '../audio/player';
import { useStore, type Section } from '../lib/store';
import * as I from './Icons';

const ITEMS: { id: Section; label: string; icon: (p: { size?: number }) => React.JSX.Element; hint: string }[] = [
  { id: 'studio', label: 'Studio', icon: I.Piano, hint: 'Transcribe recordings and read the sheet' },
  { id: 'training', label: 'Training', icon: I.Chart, hint: 'How the models learn (training history)' },
  { id: 'benchmarks', label: 'Benchmarks', icon: I.Bars, hint: 'Full-recording benchmarks' },
  { id: 'models', label: 'Models', icon: I.Layers, hint: 'Model architectures' },
  { id: 'colab', label: 'Colab', icon: I.Code, hint: 'Colab commands for each version' },
];

export function NavRail() {
  const section = useStore((s) => s.section);
  const go = (id: Section) => {
    if (id !== 'studio') player.pause();
    useStore.setState({ section: id });
  };
  return (
    <nav className="rail" aria-label="Sections">
      {ITEMS.map(({ id, label, icon: Icon, hint }) => (
        <button key={id} className={`rail-item ${section === id ? 'on' : ''}`} title={hint} aria-current={section === id ? 'page' : undefined} onClick={() => go(id)}>
          <Icon size={20} />
          <span>{label}</span>
        </button>
      ))}
    </nav>
  );
}
