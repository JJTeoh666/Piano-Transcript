// Performance seconds <-> score ticks <-> Verovio quarter-note stamps (qstamp).

import type { TickTable } from './types';

/** Index of the last element <= value in a sorted array (or -1). */
export function bisectRight(values: ArrayLike<number>, value: number): number {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (values[mid] <= value) low = mid + 1;
    else high = mid;
  }
  return low - 1;
}

/** Piecewise-linear interpolation y(x) over sorted xs, extrapolating with the end segments. */
export function interpolate(xs: ArrayLike<number>, ys: ArrayLike<number>, x: number): number {
  const n = xs.length;
  if (n === 0) return 0;
  if (n === 1) return ys[0];
  let i = bisectRight(xs, x);
  i = Math.max(0, Math.min(n - 2, i));
  const x0 = xs[i];
  const x1 = xs[i + 1];
  const span = x1 - x0;
  if (span <= 0) return ys[i];
  return ys[i] + ((x - x0) / span) * (ys[i + 1] - ys[i]);
}

export class ScoreClock {
  constructor(private table: TickTable, private firstTick: number, private divisions = 24) {}

  tick(seconds: number): number {
    return interpolate(this.table.seconds, this.table.ticks, seconds);
  }

  seconds(tick: number): number {
    return interpolate(this.table.ticks, this.table.seconds, tick);
  }

  /** Verovio qstamp (quarter notes from the start of the first written measure). */
  qstamp(seconds: number): number {
    return (this.tick(seconds) - this.firstTick) / this.divisions;
  }

  secondsAtQ(qstamp: number): number {
    return this.seconds(qstamp * this.divisions + this.firstTick);
  }
}

export function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) seconds = 0;
  const minutes = Math.floor(seconds / 60);
  const rest = seconds - minutes * 60;
  return `${minutes}:${rest.toFixed(1).padStart(4, '0')}`;
}

const NAMES = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B'];
export function pitchName(pitch: number): string {
  return `${NAMES[pitch % 12]}${Math.floor(pitch / 12) - 1}`;
}
export function isBlackKey(pitch: number): boolean {
  return [1, 3, 6, 8, 10].includes(pitch % 12);
}
