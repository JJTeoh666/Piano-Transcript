import { describe, expect, it } from 'vitest';
import { activeAt, Anchor, dropOutliers, locate, mergeAnchors, noteSpans } from './cursor';

const anchors: Anchor[] = [
  { q: 0, x: 100, top: 10, bottom: 90, system: 0, right: 500 },
  { q: 1, x: 200, top: 10, bottom: 90, system: 0, right: 500 },
  { q: 2, x: 400, top: 10, bottom: 90, system: 0, right: 500 },
  { q: 3, x: 120, top: 120, bottom: 200, system: 1, right: 500 },
];

describe('locate', () => {
  it('interpolates between onsets on one line', () => {
    expect(locate(anchors, 0.5)!.x).toBe(150);
    expect(locate(anchors, 1.5)!.x).toBe(300);
  });
  it('runs to the end of the line before a line break', () => {
    const spot = locate(anchors, 2.5)!;
    expect(spot.x).toBe(450);
    expect(spot.system).toBe(0);
    expect(locate(anchors, 3)!.system).toBe(1);
  });
  it('clamps before the first onset', () => {
    expect(locate(anchors, -2)!.x).toBe(100);
  });
});

describe('timemap helpers', () => {
  const timemap = [
    { qstamp: 0, tstamp: 0, on: ['a', 'b'] },
    { qstamp: 1, tstamp: 500, off: ['a'], on: ['c'] },
    { qstamp: 2, tstamp: 1000, off: ['b', 'c'] },
  ];
  it('finds the notes sounding at a time', () => {
    const spans = noteSpans(timemap);
    expect([...activeAt(spans, 0.5)].sort()).toEqual(['a', 'b']);
    expect([...activeAt(spans, 1)].sort()).toEqual(['b', 'c']);
    expect(activeAt(spans, 2).size).toBe(0);
  });
  it('keeps one anchor per onset time (the leftmost)', () => {
    const merged = mergeAnchors([
      { ...anchors[1], x: 220 }, anchors[1], anchors[0],
    ]);
    expect(merged.map((a) => [a.q, a.x])).toEqual([[0, 100], [1, 200]]);
  });
});

describe('dropOutliers', () => {
  const at = (q: number, x: number, system: number): Anchor => ({ q, x, system, top: system * 100, bottom: system * 100 + 80, right: 900 });
  it('drops a stray onset placed on another line', () => {
    // the bug seen in the app: an id shared with another element put one onset on line 1 while playing line 6
    const anchors = [at(120, 507, 6), at(120.5, 518, 6), at(121, 55, 1), at(122, 584, 6), at(123, 620, 6)];
    expect(dropOutliers(anchors).map((a) => a.q)).toEqual([120, 120.5, 122, 123]);
  });
  it('drops a lone forward jump that the next onset contradicts', () => {
    const anchors = [at(0, 100, 0), at(1, 50, 3), at(2, 200, 0)];
    expect(dropOutliers(anchors).map((a) => a.q)).toEqual([0, 2]);
  });
  it('keeps real line breaks', () => {
    const anchors = [at(0, 100, 0), at(1, 800, 0), at(2, 90, 1), at(3, 300, 1)];
    expect(dropOutliers(anchors)).toHaveLength(4);
  });
});
