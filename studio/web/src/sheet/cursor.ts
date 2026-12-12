// Where the playback cursor sits on the engraved sheet, from Verovio's timemap and note positions.

import { bisectRight } from '../lib/timing';

export interface TimemapEntry {
  qstamp: number;
  tstamp: number;
  on?: string[];
  off?: string[];
  restsOn?: string[];
  restsOff?: string[];
  measureOn?: string;
}

/** One onset position on the page: quarter stamp, x and the system's vertical span (container px). */
export interface Anchor {
  q: number;
  x: number;
  top: number;
  bottom: number;
  system: number; // index of the system (line of music), in reading order
  right: number; // right edge of that system's last measure
}

export interface CursorSpot { x: number; top: number; bottom: number; system: number }

export function locate(anchors: Anchor[], q: number, qs: number[] = anchors.map((a) => a.q)): CursorSpot | null {
  if (!anchors.length) return null;
  const i = bisectRight(qs, q);
  if (i < 0) {
    const first = anchors[0];
    return { x: first.x, top: first.top, bottom: first.bottom, system: first.system };
  }
  const a = anchors[i];
  const next = anchors[i + 1];
  if (!next) {
    const x = Math.min(a.right, a.x + Math.max(0, q - a.q) * 40);
    return { x, top: a.top, bottom: a.bottom, system: a.system };
  }
  const span = next.q - a.q;
  const fraction = span > 0 ? Math.min(1, Math.max(0, (q - a.q) / span)) : 0;
  const end = next.system === a.system ? next.x : a.right;
  return { x: a.x + fraction * (end - a.x), top: a.top, bottom: a.bottom, system: a.system };
}

/** Anchors sorted by q; keeps the leftmost x when several voices start at the same time. */
export function mergeAnchors(raw: Anchor[]): Anchor[] {
  const sorted = [...raw].sort((a, b) => a.q - b.q || a.x - b.x);
  const merged: Anchor[] = [];
  for (const anchor of sorted) {
    const last = merged[merged.length - 1];
    if (last && Math.abs(last.q - anchor.q) < 1e-6) continue;
    merged.push(anchor);
  }
  return merged;
}

/** Note on/off quarter stamps by element id. */
export function noteSpans(timemap: TimemapEntry[]): Map<string, [number, number]> {
  const spans = new Map<string, [number, number]>();
  for (const entry of timemap) {
    for (const id of entry.on ?? []) spans.set(id, [entry.qstamp, Infinity]);
    for (const id of entry.off ?? []) {
      const span = spans.get(id);
      if (span) span[1] = entry.qstamp;
    }
  }
  return spans;
}

/** Ids sounding at q (on <= q < off). */
export function activeAt(spans: Map<string, [number, number]>, q: number): Set<string> {
  const active = new Set<string>();
  for (const [id, [on, off]] of spans) if (on <= q && q < off) active.add(id);
  return active;
}

/**
 * Remove anchors that break reading order (a later onset placed on an earlier line, or left of
 * the previous onset on the same line). Such points would make the cursor jump away and back.
 */
export function dropOutliers(anchors: Anchor[]): Anchor[] {
  const kept: Anchor[] = [];
  for (let i = 0; i < anchors.length; i++) {
    const a = anchors[i];
    const previous = kept[kept.length - 1];
    if (!previous) {
      // the first anchor: trust it unless the next two disagree with it
      const [b, c] = [anchors[i + 1], anchors[i + 2]];
      if (b && c && b.system === c.system && b.system < a.system) continue;
      kept.push(a);
      continue;
    }
    if (a.system < previous.system) continue;
    if (a.system === previous.system && a.x < previous.x - 4) continue;
    if (a.system > previous.system) {
      // a jump to a later line must be confirmed by the following onset (not a lone stray point)
      const next = anchors[i + 1];
      if (next && next.system === previous.system && next.x >= previous.x - 4) continue;
    }
    kept.push(a);
  }
  return kept;
}
