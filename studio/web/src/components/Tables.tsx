import { useVirtualizer } from '@tanstack/react-virtual';
import { useEffect, useMemo, useRef, useState } from 'react';
import { player } from '../audio/player';
import { useStore } from '../lib/store';
import { bisectRight, formatTime, pitchName } from '../lib/timing';

interface Column<Row> {
  key: string;
  label: string;
  width: string;
  align?: 'right';
  value: (row: Row) => number | string;
  render?: (row: Row) => React.ReactNode;
}

interface Props<Row> {
  rows: Row[];
  columns: Column<Row>[];
  start: (row: Row) => number;
  end: (row: Row) => number;
  empty: string;
}

function DataTable<Row>({ rows, columns, start, end, empty }: Props<Row>) {
  const [sort, setSort] = useState<{ key: string; down: boolean }>({ key: 'start', down: false });
  const [follow, setFollow] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const [current, setCurrent] = useState<number>(-1);

  const sorted = useMemo(() => {
    const column = columns.find((c) => c.key === sort.key) ?? columns[0];
    const order = rows.map((row, index) => ({ row, index, value: column.value(row) }));
    order.sort((a, b) => (a.value < b.value ? -1 : a.value > b.value ? 1 : a.index - b.index) * (sort.down ? -1 : 1));
    return order.map((item) => item.row);
  }, [rows, columns, sort]);

  const starts = useMemo(() => sorted.map(start), [sorted, start]);
  const byTime = sort.key === 'start' && !sort.down;

  const virtualizer = useVirtualizer({
    count: sorted.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 34,
    overscan: 12,
  });

  useEffect(() => {
    let last = -2;
    return player.onTick((seconds, playing) => {
      const index = byTime ? bisectRight(starts, seconds + 1e-6) : -1;
      if (index !== last) {
        last = index;
        setCurrent(index);
        if (follow && index >= 0) virtualizer.scrollToIndex(index, { align: playing ? 'center' : 'auto', behavior: 'auto' });
      }
    });
  }, [starts, byTime, follow, virtualizer]);

  if (!rows.length) return <div className="empty-state"><h3>{empty}</h3></div>;

  const template = columns.map((c) => c.width).join(' ');
  return (
    <div className="table">
      <div className="table-head" style={{ gridTemplateColumns: template }}>
        {columns.map((column) => (
          <button key={column.key} className={`th ${column.align ?? ''} ${sort.key === column.key ? 'sorted' : ''}`}
            onClick={() => setSort({ key: column.key, down: sort.key === column.key ? !sort.down : false })}>
            {column.label}
            {sort.key === column.key && <span className="arrow">{sort.down ? '▾' : '▴'}</span>}
          </button>
        ))}
      </div>
      <div className="table-body" ref={scrollRef} onWheel={() => setFollow(false)}>
        <div style={{ height: virtualizer.getTotalSize(), position: 'relative' }}>
          {virtualizer.getVirtualItems().map((item) => {
            const row = sorted[item.index];
            const playing = byTime && item.index === current && player.position() < end(row);
            return (
              <div key={item.key} className={`tr ${item.index === current ? 'current' : ''} ${playing ? 'playing' : ''}`}
                style={{ transform: `translateY(${item.start}px)`, gridTemplateColumns: template }}
                onClick={() => player.seek(start(row))}>
                {columns.map((column) => (
                  <span key={column.key} className={`td ${column.align ?? ''}`}>
                    {column.render ? column.render(row) : column.value(row)}
                  </span>
                ))}
              </div>
            );
          })}
        </div>
      </div>
      <div className="table-foot">
        <span className="muted">{rows.length} rows · click a row to jump there</span>
        {byTime && (
          <label className="mini-toggle">
            <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow playback
          </label>
        )}
      </div>
    </div>
  );
}

interface NoteRow { i: number; pitch: number; name: string; start: number; end: number; velocity: number; confidence: number }

const noteColumns: Column<NoteRow>[] = [
  { key: 'i', label: '#', width: '56px', align: 'right', value: (r) => r.i + 1 },
  { key: 'pitch', label: 'Note', width: '1fr', value: (r) => r.pitch, render: (r) => <span className="note-name">{r.name || pitchName(r.pitch)}</span> },
  { key: 'key', label: 'MIDI', width: '64px', align: 'right', value: (r) => r.pitch },
  { key: 'start', label: 'Start', width: '1fr', align: 'right', value: (r) => r.start, render: (r) => formatTime(r.start) },
  { key: 'length', label: 'Length', width: '1fr', align: 'right', value: (r) => r.end - r.start, render: (r) => `${(r.end - r.start).toFixed(3)} s` },
  { key: 'velocity', label: 'Velocity', width: '1fr', align: 'right', value: (r) => r.velocity },
  {
    key: 'confidence', label: 'Confidence', width: '1.4fr', value: (r) => r.confidence,
    render: (r) => <span className="meter"><i style={{ width: `${r.confidence * 100}%` }} /><b>{Math.round(r.confidence * 100)}%</b></span>,
  },
];

export function NotesTable() {
  const notes = useStore((s) => s.results[s.kind]?.notes);
  const rows = useMemo<NoteRow[]>(() => {
    if (!notes) return [];
    return notes.pitch.map((pitch, i) => ({
      i, pitch, name: notes.name[i], start: notes.start[i], end: notes.end[i], velocity: notes.velocity[i], confidence: notes.confidence[i],
    }));
  }, [notes]);
  return <DataTable rows={rows} columns={noteColumns} start={startOf} end={endOf} empty="No notes yet. Transcribe the recording first." />;
}

interface ChordRow { i: number; name: string; start: number; end: number }

const chordColumns: Column<ChordRow>[] = [
  { key: 'i', label: '#', width: '56px', align: 'right', value: (r) => r.i + 1 },
  { key: 'name', label: 'Chord', width: '2fr', value: (r) => r.name, render: (r) => <span className="note-name">{r.name}</span> },
  { key: 'start', label: 'Start', width: '1fr', align: 'right', value: (r) => r.start, render: (r) => formatTime(r.start) },
  { key: 'end', label: 'End', width: '1fr', align: 'right', value: (r) => r.end, render: (r) => formatTime(r.end) },
  { key: 'length', label: 'Length', width: '1fr', align: 'right', value: (r) => r.end - r.start, render: (r) => `${(r.end - r.start).toFixed(2)} s` },
];

export function ChordsTable() {
  const chords = useStore((s) => s.results[s.kind]?.chords);
  const rows = useMemo<ChordRow[]>(() => (chords ?? []).map((c, i) => ({ i, ...c })), [chords]);
  return <DataTable rows={rows} columns={chordColumns} start={startOf} end={endOf} empty="No chords detected." />;
}

function startOf(row: { start: number }) { return row.start; }
function endOf(row: { end: number }) { return row.end; }
