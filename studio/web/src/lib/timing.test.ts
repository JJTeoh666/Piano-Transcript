import { describe, expect, it } from 'vitest';
import { bisectRight, formatTime, interpolate, pitchName, ScoreClock } from './timing';

describe('interpolate', () => {
  it('is exact at the points and linear between them', () => {
    const xs = [0, 1, 3];
    const ys = [10, 20, 40];
    expect(interpolate(xs, ys, 1)).toBe(20);
    expect(interpolate(xs, ys, 2)).toBe(30);
  });
  it('extrapolates with the end segments', () => {
    expect(interpolate([0, 1], [0, 2], -1)).toBe(-2);
    expect(interpolate([0, 1], [0, 2], 3)).toBe(6);
  });
  it('bisectRight finds the last value <= x', () => {
    expect(bisectRight([1, 2, 2, 5], 2)).toBe(2);
    expect(bisectRight([1, 2], 0)).toBe(-1);
  });
});

describe('ScoreClock', () => {
  // A rubato map: beat 1 lasts 0.5 s, beat 2 lasts 1 s; the first written measure starts at tick 12 (pickup).
  const table = { ticks: [12, 36, 60, 84], seconds: [1, 1.5, 2.5, 3.5] };
  const clock = new ScoreClock(table, 12);

  it('maps seconds to quarter stamps from the first measure', () => {
    expect(clock.qstamp(1)).toBe(0);
    expect(clock.qstamp(1.5)).toBe(1);
    expect(clock.qstamp(2)).toBe(1.5);
  });
  it('round-trips through seconds', () => {
    for (const q of [0, 0.25, 1, 1.75, 2.5]) expect(clock.qstamp(clock.secondsAtQ(q))).toBeCloseTo(q, 9);
  });
});

describe('labels', () => {
  it('formats time and pitch names', () => {
    expect(formatTime(75.25)).toBe('1:15.3');
    expect(formatTime(-1)).toBe('0:00.0');
    expect(pitchName(60)).toBe('C4');
    expect(pitchName(70)).toBe('B♭4');
  });
});
