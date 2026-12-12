// Canvas piano roll: waveform, notes, pedal and chord lanes. The static layer redraws only when the
// view changes; the cursor layer (cursor + sounding notes) redraws each frame while playing.

import { isBlackKey, pitchName } from '../lib/timing';
import type { Chord, Envelope, NoteColumns, Span } from '../lib/types';

export interface RollData {
  notes: NoteColumns | null;
  chords: Chord[];
  pedals: Span[];
  envelope: Envelope | null;
  duration: number;
}

export interface RollEvents {
  onSeek: (seconds: number) => void;
  onHover: (info: { x: number; y: number; text: string } | null) => void;
}

const KEYS = 44;
const RULER = 22;
const WAVE = 56;
const PEDAL = 16;
const CHORDS = 28;
const GAP = 6;
const MIN_SPAN = 0.5;

function hexRgb(hex: string): [number, number, number] {
  const value = parseInt(hex.replace('#', '').slice(0, 6), 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

/** Low confidence → --note-low, high → --note-high (cached per theme, 11 steps). */
let ramp: string[] | null = null;
function confidenceColor(value: number) {
  if (!ramp) {
    const low = hexRgb(css('--note-low'));
    const high = hexRgb(css('--note-high'));
    ramp = Array.from({ length: 11 }, (_, i) => {
      const f = i / 10;
      const c = low.map((l, k) => Math.round(l + (high[k] - l) * f));
      return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
    });
  }
  return ramp[Math.max(0, Math.min(10, Math.round(value * 10)))];
}

let palette: Record<string, string> | null = null;
function css(name: string) {
  if (!palette) palette = {};
  if (!(name in palette)) palette[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888';
  return palette[name];
}

export class RollEngine {
  private ctx: CanvasRenderingContext2D;
  private overlayCtx: CanvasRenderingContext2D;
  private data: RollData = { notes: null, chords: [], pedals: [], envelope: null, duration: 0 };
  private t0 = 0;
  private t1 = 10;
  private low = 21;
  private high = 108;
  private width = 0;
  private height = 0;
  private ratio = 1;
  private frame = 0;
  private seconds = 0;
  private playing = false;
  private drag: { x: number; t0: number; t1: number; moved: boolean } | null = null;
  private observer: ResizeObserver;
  private followUntil = 0;

  constructor(private canvas: HTMLCanvasElement, private overlay: HTMLCanvasElement, private events: RollEvents) {
    this.ctx = canvas.getContext('2d', { alpha: false })!;
    this.overlayCtx = overlay.getContext('2d')!;
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas.parentElement!);
    overlay.addEventListener('wheel', this.onWheel, { passive: false });
    overlay.addEventListener('pointerdown', this.onDown);
    overlay.addEventListener('pointermove', this.onMove);
    overlay.addEventListener('pointerup', this.onUp);
    overlay.addEventListener('pointerleave', () => this.events.onHover(null));
    this.resize();
  }

  destroy() {
    this.observer.disconnect();
    cancelAnimationFrame(this.frame);
  }

  setData(data: RollData) {
    const fresh = data.duration !== this.data.duration || data.notes !== this.data.notes;
    this.data = data;
    const pitches = data.notes?.pitch ?? [];
    if (pitches.length) {
      let low = 108;
      let high = 21;
      for (const pitch of pitches) {
        if (pitch < low) low = pitch;
        if (pitch > high) high = pitch;
      }
      low = Math.max(21, low - 3);
      high = Math.min(108, high + 3);
      while (high - low < 24) {
        if (low > 21) low--;
        if (high < 108) high++;
        if (low === 21 && high === 108) break;
      }
      this.low = low;
      this.high = high;
    } else {
      this.low = 36;
      this.high = 96;
    }
    if (fresh) {
      const span = Math.min(Math.max(data.duration, 1), 20);
      this.t0 = 0;
      this.t1 = span;
    }
    this.invalidate();
  }

  refreshTheme() {
    palette = null;
    ramp = null;
    this.invalidate();
  }

  /** Visible window: fit everything. */
  fit() {
    this.t0 = 0;
    this.t1 = Math.max(this.data.duration, 1);
    this.invalidate();
  }

  zoom(factor: number, around = (this.t0 + this.t1) / 2) {
    const span = Math.min(Math.max((this.t1 - this.t0) * factor, MIN_SPAN), Math.max(this.data.duration, 1) * 1.1);
    const ratio = (around - this.t0) / (this.t1 - this.t0);
    this.setWindow(around - ratio * span, around - ratio * span + span);
  }

  private setWindow(t0: number, t1: number) {
    const span = t1 - t0;
    const max = Math.max(this.data.duration, span);
    t0 = Math.max(-span * 0.02, Math.min(t0, max - span * 0.98));
    this.t0 = t0;
    this.t1 = t0 + span;
    this.invalidate();
  }

  private resize() {
    const box = this.canvas.parentElement!.getBoundingClientRect();
    this.ratio = window.devicePixelRatio || 1;
    this.width = Math.max(200, box.width);
    this.height = Math.max(200, box.height);
    for (const canvas of [this.canvas, this.overlay]) {
      canvas.width = Math.round(this.width * this.ratio);
      canvas.height = Math.round(this.height * this.ratio);
      canvas.style.width = `${this.width}px`;
      canvas.style.height = `${this.height}px`;
    }
    this.invalidate();
  }

  private invalidate() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      this.draw();
      this.drawOverlay();
    });
  }

  // ---------------------------------------------------------------- geometry

  private get noteTop() { return RULER + WAVE + GAP; }
  private get noteBottom() { return this.height - CHORDS - PEDAL - GAP * 2; }
  private x(seconds: number) { return KEYS + ((seconds - this.t0) / (this.t1 - this.t0)) * (this.width - KEYS); }
  private time(x: number) { return this.t0 + ((x - KEYS) / (this.width - KEYS)) * (this.t1 - this.t0); }
  private rowHeight() { return (this.noteBottom - this.noteTop) / (this.high - this.low + 1); }
  private y(pitch: number) { return this.noteTop + (this.high - pitch) * this.rowHeight(); }

  // ---------------------------------------------------------------- drawing

  private draw() {
    const { ctx, width, height } = this;
    ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    const surface = css('--surface');
    const muted = css('--muted');
    const line = css('--line');
    const stripe = css('--roll-stripe');
    const text = css('--text-2');
    ctx.fillStyle = surface;
    ctx.fillRect(0, 0, width, height);
    const rh = this.rowHeight();

    // key stripes
    for (let pitch = this.low; pitch <= this.high; pitch++) {
      if (isBlackKey(pitch)) {
        ctx.fillStyle = stripe;
        ctx.fillRect(KEYS, this.y(pitch), width - KEYS, rh);
      }
      if (pitch % 12 === 0) {
        ctx.fillStyle = line;
        ctx.fillRect(KEYS, this.y(pitch) + rh - 0.5, width - KEYS, 1);
      }
    }

    // time grid + ruler
    const span = this.t1 - this.t0;
    const step = [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300].find((s) => (s / span) * (width - KEYS) >= 70) ?? 600;
    ctx.font = '11px "Segoe UI Variable Text", "Segoe UI", sans-serif';
    ctx.textBaseline = 'middle';
    for (let t = Math.ceil(this.t0 / step) * step; t <= this.t1; t += step) {
      const x = Math.round(this.x(t)) + 0.5;
      ctx.fillStyle = line;
      ctx.fillRect(x, RULER, 1, height - RULER);
      ctx.fillStyle = muted;
      const minutes = Math.floor(t / 60);
      const secs = t - minutes * 60;
      const label = step < 1 ? `${minutes}:${secs.toFixed(step < 0.25 ? 2 : 1).padStart(4, '0')}` : `${minutes}:${String(Math.round(secs)).padStart(2, '0')}`;
      ctx.fillText(label, x + 4, RULER / 2);
    }

    // waveform
    const envelope = this.data.envelope;
    const waveMid = RULER + WAVE / 2;
    if (envelope && envelope.times.length) {
      ctx.fillStyle = css('--wave');
      ctx.beginPath();
      const { times, peaks } = envelope;
      const upper: [number, number][] = [];
      for (let i = 0; i < times.length; i++) {
        const t = times[i];
        if (t < this.t0 - span * 0.05 || t > this.t1 + span * 0.05) continue;
        upper.push([this.x(t), peaks[i] * (WAVE / 2 - 3)]);
      }
      if (upper.length) {
        ctx.moveTo(upper[0][0], waveMid - upper[0][1]);
        for (const [x, h] of upper) ctx.lineTo(x, waveMid - h);
        for (let i = upper.length - 1; i >= 0; i--) ctx.lineTo(upper[i][0], waveMid + upper[i][1]);
        ctx.closePath();
        ctx.fill();
      }
    } else {
      ctx.fillStyle = muted;
      ctx.fillText('No recording loaded', KEYS + 10, waveMid);
    }

    // notes
    const notes = this.data.notes;
    if (notes) {
      const pad = Math.min(1.5, rh * 0.12);
      for (let i = 0; i < notes.pitch.length; i++) {
        const start = notes.start[i];
        const end = notes.end[i];
        if (end < this.t0 || start > this.t1) continue;
        const pitch = notes.pitch[i];
        if (pitch < this.low || pitch > this.high) continue;
        const x0 = this.x(start);
        const x1 = Math.max(x0 + 2, this.x(end));
        ctx.fillStyle = confidenceColor(notes.confidence[i]);
        roundRect(ctx, x0, this.y(pitch) + pad, x1 - x0, rh - pad * 2, Math.min(3, rh / 3));
        ctx.fill();
      }
    }

    // pedal lane
    const pedalTop = this.noteBottom + GAP;
    ctx.fillStyle = css('--roll-lane');
    ctx.fillRect(KEYS, pedalTop, width - KEYS, PEDAL);
    ctx.fillStyle = css('--pedal');
    for (const pedal of this.data.pedals) {
      if (pedal.end < this.t0 || pedal.start > this.t1) continue;
      const x0 = this.x(pedal.start);
      roundRect(ctx, x0, pedalTop + 3, Math.max(2, this.x(pedal.end) - x0), PEDAL - 6, 3);
      ctx.fill();
    }

    // chord lane
    const chordTop = pedalTop + PEDAL + GAP;
    ctx.fillStyle = css('--roll-lane');
    ctx.fillRect(KEYS, chordTop, width - KEYS, CHORDS);
    this.data.chords.forEach((chord, index) => {
      if (chord.end < this.t0 || chord.start > this.t1) return;
      const x0 = this.x(chord.start);
      const w = Math.max(2, this.x(chord.end) - x0);
      ctx.fillStyle = index % 2 ? css('--chord-a') : css('--chord-b');
      roundRect(ctx, x0 + 0.5, chordTop + 3, w - 1, CHORDS - 6, 4);
      ctx.fill();
      ctx.font = '600 11px "Segoe UI Variable Text", "Segoe UI", sans-serif';
      const label = chord.name;
      if (ctx.measureText(label).width + 8 < w) {
        ctx.fillStyle = text;
        ctx.fillText(label, x0 + 5, chordTop + CHORDS / 2);
      }
    });

    // keyboard gutter
    ctx.fillStyle = css('--panel');
    ctx.fillRect(0, 0, KEYS, height);
    for (let pitch = this.low; pitch <= this.high; pitch++) {
      const y = this.y(pitch);
      ctx.fillStyle = isBlackKey(pitch) ? css('--key-black') : css('--key-white');
      ctx.fillRect(isBlackKey(pitch) ? 14 : 4, y + 0.5, isBlackKey(pitch) ? KEYS - 18 : KEYS - 8, Math.max(1, rh - 1));
      if (pitch % 12 === 0 && rh * 12 > 40) {
        ctx.fillStyle = muted;
        ctx.font = '10px "Segoe UI Variable Text", "Segoe UI", sans-serif';
        ctx.fillText(pitchName(pitch), 6, y + rh / 2);
      }
    }
    ctx.fillStyle = muted;
    ctx.font = '10px "Segoe UI Variable Text", "Segoe UI", sans-serif';
    ctx.fillText('Audio', 6, waveMid);
    ctx.fillText('Ped.', 8, pedalTop + PEDAL / 2);
    ctx.fillText('Chord', 4, chordTop + CHORDS / 2);
    ctx.fillStyle = line;
    ctx.fillRect(KEYS - 0.5, 0, 1, height);
  }

  private drawOverlay() {
    const { overlayCtx: ctx, width, height } = this;
    ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const x = this.x(this.seconds);
    if (x < KEYS || x > width) return;
    const notes = this.data.notes;
    const rh = this.rowHeight();
    if (notes) {
      ctx.strokeStyle = css('--cursor');
      ctx.lineWidth = 2;
      ctx.fillStyle = css('--key-active');
      for (let i = 0; i < notes.pitch.length; i++) {
        if (notes.start[i] > this.seconds || notes.end[i] <= this.seconds) continue;
        const pitch = notes.pitch[i];
        if (pitch < this.low || pitch > this.high) continue;
        const x0 = this.x(notes.start[i]);
        const y = this.y(pitch);
        roundRect(ctx, x0, y + 1, Math.max(2, this.x(notes.end[i]) - x0), rh - 2, Math.min(3, rh / 3));
        ctx.stroke();
        ctx.fillRect(isBlackKey(pitch) ? 14 : 4, y + 0.5, isBlackKey(pitch) ? KEYS - 18 : KEYS - 8, Math.max(1, rh - 1));
      }
    }
    ctx.fillStyle = css('--cursor');
    ctx.fillRect(Math.round(x) - 1, RULER, 2, height - RULER);
    ctx.beginPath();
    ctx.moveTo(x - 6, RULER - 8);
    ctx.lineTo(x + 6, RULER - 8);
    ctx.lineTo(x, RULER);
    ctx.closePath();
    ctx.fill();
  }

  update(seconds: number, playing: boolean) {
    this.seconds = seconds;
    this.playing = playing;
    const span = this.t1 - this.t0;
    if (playing && performance.now() > this.followUntil && (seconds > this.t0 + span * 0.85 || seconds < this.t0)) {
      this.setWindow(seconds - span * 0.1, seconds + span * 0.9);
      return;
    }
    if (!playing && (seconds < this.t0 || seconds > this.t1)) {
      this.setWindow(seconds - span * 0.25, seconds + span * 0.75);
      return;
    }
    this.drawOverlay();
  }

  // ---------------------------------------------------------------- input

  private onWheel = (event: WheelEvent) => {
    event.preventDefault();
    const rect = this.overlay.getBoundingClientRect();
    const t = this.time(event.clientX - rect.left);
    this.followUntil = performance.now() + 2500;
    if (event.ctrlKey || event.metaKey) {
      this.zoom(Math.exp(event.deltaY * 0.0025), t);
    } else {
      const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
      const shift = (delta / (this.width - KEYS)) * (this.t1 - this.t0);
      this.setWindow(this.t0 + shift, this.t1 + shift);
    }
  };

  private onDown = (event: PointerEvent) => {
    if (event.button !== 0) return;
    this.overlay.setPointerCapture(event.pointerId);
    this.drag = { x: event.clientX, t0: this.t0, t1: this.t1, moved: false };
  };

  private onMove = (event: PointerEvent) => {
    const rect = this.overlay.getBoundingClientRect();
    if (this.drag) {
      const dx = event.clientX - this.drag.x;
      if (Math.abs(dx) > 3) this.drag.moved = true;
      if (this.drag.moved) {
        this.followUntil = performance.now() + 2500;
        const shift = (-dx / (this.width - KEYS)) * (this.drag.t1 - this.drag.t0);
        this.setWindow(this.drag.t0 + shift, this.drag.t1 + shift);
        this.overlay.style.cursor = 'grabbing';
      }
      return;
    }
    this.hover(event.clientX - rect.left, event.clientY - rect.top);
  };

  private onUp = (event: PointerEvent) => {
    const drag = this.drag;
    this.drag = null;
    this.overlay.style.cursor = '';
    if (drag && !drag.moved) {
      const rect = this.overlay.getBoundingClientRect();
      const x = event.clientX - rect.left;
      if (x >= KEYS) this.events.onSeek(Math.max(0, Math.min(this.time(x), this.data.duration)));
    }
  };

  private hover(x: number, y: number) {
    const notes = this.data.notes;
    if (!notes || x < KEYS || y < this.noteTop || y > this.noteBottom) {
      if (x >= KEYS && y >= this.noteBottom + GAP + PEDAL + GAP) {
        const t = this.time(x);
        const chord = this.data.chords.find((c) => c.start <= t && t < c.end);
        return this.events.onHover(chord ? { x, y, text: `${chord.name} · ${chord.start.toFixed(2)}–${chord.end.toFixed(2)} s` } : null);
      }
      return this.events.onHover(null);
    }
    const t = this.time(x);
    const pitch = this.high - Math.floor((y - this.noteTop) / this.rowHeight());
    for (let i = 0; i < notes.pitch.length; i++) {
      if (notes.pitch[i] === pitch && notes.start[i] <= t && t <= notes.end[i]) {
        const text = `${notes.name[i] || pitchName(pitch)} · ${notes.start[i].toFixed(2)}–${notes.end[i].toFixed(2)} s · vel ${notes.velocity[i]} · ${(notes.confidence[i] * 100).toFixed(0)}%`;
        return this.events.onHover({ x, y, text });
      }
    }
    this.events.onHover(null);
  }
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, Math.max(0, Math.min(r, w / 2, h / 2)));
  else ctx.rect(x, y, w, h);
}
