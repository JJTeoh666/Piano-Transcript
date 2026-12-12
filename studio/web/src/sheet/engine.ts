// Imperative sheet renderer: Verovio pages in the DOM, a playback cursor that moves every frame,
// highlighted sounding notes, click-to-seek, auto-scroll and optional note-name labels.

import { ScoreClock } from '../lib/timing';
import type { SheetData } from '../lib/types';
import { activeAt, Anchor, dropOutliers, locate, mergeAnchors, noteSpans, TimemapEntry } from './cursor';

const BASE_SCALE = 34; // Verovio scale at 100 % zoom
const PAGE_GAP = 18;
const STEP: Record<string, number> = { c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11 };
const ACCIDENTALS: Record<number, string> = { [-2]: '𝄫', [-1]: '♭', 0: '', 1: '♯', 2: '𝄪' };

interface SystemBox { top: number; bottom: number; right: number }

export interface EngineEvents {
  onSeek: (seconds: number) => void;
  onStatus: (status: { rendering: boolean; pages: number; error?: string }) => void;
}

export class SheetEngine {
  private worker: Worker;
  private requestId = 0;
  private latest = 0;
  private data: SheetData | null = null;
  private clock: ScoreClock | null = null;
  private timemap: TimemapEntry[] = [];
  private spans = new Map<string, [number, number]>();
  private restQ = new Map<string, number>();
  private anchors: Anchor[] = [];
  private anchorQs: number[] = [];
  private systems: SystemBox[] = [];
  private active = new Set<string>();
  private zoom = 100;
  private width = 0;
  private noteNames = false;
  private lastSystem = -1;
  private followUntil = 0;
  private lastSeconds = 0;
  private playing = false;
  private resizeTimer = 0;
  private observer: ResizeObserver;
  private labels: Record<string, [string, number, number]> | null = null;
  /** Notes, rests and chords by id (only these: other SVG elements may reuse an id). */
  private elements = new Map<string, Element>();

  constructor(
    private scroll: HTMLElement,
    private pages: HTMLElement,
    private cursor: HTMLElement,
    private overlay: HTMLElement,
    private events: EngineEvents,
  ) {
    this.worker = new Worker(new URL('./verovio.worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (event) => this.onMessage(event.data);
    this.pages.addEventListener('click', this.onClick);
    this.scroll.addEventListener('wheel', this.onUserScroll, { passive: true });
    this.scroll.addEventListener('pointerdown', this.onUserScroll, { passive: true });
    this.width = this.availableWidth();
    this.observer = new ResizeObserver(() => {
      const width = this.availableWidth();
      if (Math.abs(width - this.width) < 8) return;
      this.width = width;
      clearTimeout(this.resizeTimer);
      this.resizeTimer = window.setTimeout(() => this.relayout(), 180);
    });
    this.observer.observe(this.scroll);
  }

  destroy() {
    this.observer.disconnect();
    this.worker.terminate();
    this.pages.removeEventListener('click', this.onClick);
    this.scroll.removeEventListener('wheel', this.onUserScroll);
    this.scroll.removeEventListener('pointerdown', this.onUserScroll);
  }

  private availableWidth() {
    const style = getComputedStyle(this.scroll);
    const inner = this.scroll.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    return Math.max(480, Math.min(inner, 1500));
  }

  private options() {
    const scale = Math.round(BASE_SCALE * (this.zoom / 100));
    const pageWidth = Math.round((this.width * 100) / scale);
    return { scale, pageWidth, pageHeight: Math.round(pageWidth * 1.3), adjustPageHeight: true };
  }

  setScore(data: SheetData | null) {
    this.data = data;
    this.labels = null;
    if (!data) {
      this.pages.innerHTML = '';
      this.overlay.innerHTML = '';
      this.cursor.style.display = 'none';
      this.anchors = [];
      return;
    }
    this.clock = new ScoreClock(data.tick_table, data.first_tick, data.divisions);
    this.events.onStatus({ rendering: true, pages: 0 });
    this.post({ type: 'load', musicxml: data.musicxml, options: this.options() });
  }

  setZoom(zoom: number) {
    if (zoom === this.zoom) return;
    this.zoom = zoom;
    this.relayout();
  }

  setNoteNames(on: boolean) {
    this.noteNames = on;
    this.drawLabels();
  }

  private relayout() {
    if (!this.data) return;
    this.events.onStatus({ rendering: true, pages: this.pages.childElementCount });
    this.post({ type: 'layout', options: this.options() });
  }

  private post(message: Record<string, unknown>) {
    const id = ++this.requestId;
    if (message.type !== 'labels') this.latest = id;
    this.worker.postMessage({ ...message, id });
  }

  private onMessage(message: any) {
    if (message.type === 'labels') {
      this.labels = message.labels;
      this.drawLabels();
      return;
    }
    if (message.id !== this.latest) return; // superseded by a newer score or zoom
    if (message.type === 'error') {
      this.events.onStatus({ rendering: false, pages: 0, error: message.error });
      return;
    }
    if (message.type === 'loaded') {
      this.timemap = message.timemap as TimemapEntry[];
      this.spans = noteSpans(this.timemap);
      this.restQ = new Map();
      for (const entry of this.timemap) for (const id of entry.restsOn ?? []) this.restQ.set(id, entry.qstamp);
    }
    const keepRatio = this.scroll.scrollHeight > 0 ? this.scroll.scrollTop / this.scroll.scrollHeight : 0;
    this.insertPages(message.pages as string[]);
    this.measure();
    this.active.clear();
    this.lastSystem = -1;
    if (message.type === 'layout') this.scroll.scrollTop = keepRatio * this.scroll.scrollHeight;
    this.update(this.lastSeconds, this.playing, true);
    this.events.onStatus({ rendering: false, pages: message.pages.length });
    if (this.noteNames) this.requestLabels();
  }

  private insertPages(svgs: string[]) {
    const fragment = document.createDocumentFragment();
    for (const svg of svgs) {
      const page = document.createElement('div');
      page.className = 'sheet-page';
      page.innerHTML = svg;
      fragment.appendChild(page);
    }
    this.pages.replaceChildren(fragment);
    this.pages.style.gap = `${PAGE_GAP}px`;
    this.elements = new Map();
    this.pages.querySelectorAll('g.note, g.rest, g.chord').forEach((element) => {
      if (element.id && !this.elements.has(element.id)) this.elements.set(element.id, element);
    });
  }

  /** Positions of every onset (relative to the pages container), grouped by system. */
  private measure() {
    const origin = this.pages.getBoundingClientRect();
    const systemIndex = new Map<Element, number>();
    this.systems = [];
    this.pages.querySelectorAll('g.system').forEach((system) => {
      const box = system.getBoundingClientRect();
      const measures = system.querySelectorAll('g.measure');
      const last = measures[measures.length - 1]?.getBoundingClientRect();
      systemIndex.set(system, this.systems.length);
      const staves = system.querySelectorAll('g.staff');
      const top = staves.length ? staves[0].getBoundingClientRect().top : box.top;
      const bottom = staves.length ? staves[staves.length - 1].getBoundingClientRect().bottom : box.bottom;
      this.systems.push({ top: top - origin.top - 10, bottom: bottom - origin.top + 10, right: (last?.right ?? box.right) - origin.left });
    });
    const raw: Anchor[] = [];
    for (const entry of this.timemap) {
      const ids = [...(entry.on ?? []), ...(entry.restsOn ?? [])];
      for (const id of ids) {
        const element = this.elements.get(id);
        if (!element) continue;
        const head = element.querySelector('.notehead') ?? element;
        const rect = head.getBoundingClientRect();
        if (!rect.width && !rect.height) continue;
        const system = element.closest('g.system');
        const index = system ? systemIndex.get(system) ?? 0 : 0;
        const box = this.systems[index];
        raw.push({ q: entry.qstamp, x: rect.left + rect.width / 2 - origin.left, top: box?.top ?? 0, bottom: box?.bottom ?? 0, system: index, right: box?.right ?? 0 });
      }
    }
    this.anchors = dropOutliers(mergeAnchors(raw));
    this.anchorQs = this.anchors.map((a) => a.q);
  }

  /** Move the cursor and note highlights to a performance time (called every animation frame while playing). */
  update(seconds: number, playing: boolean, force = false) {
    this.lastSeconds = seconds;
    this.playing = playing;
    if (!this.clock || !this.anchors.length) {
      this.cursor.style.display = 'none';
      return;
    }
    const q = this.clock.qstamp(seconds);
    const spot = locate(this.anchors, q, this.anchorQs);
    if (!spot) return;
    this.cursor.style.display = 'block';
    this.cursor.style.transform = `translate3d(${spot.x.toFixed(1)}px, ${spot.top.toFixed(1)}px, 0)`;
    this.cursor.style.height = `${(spot.bottom - spot.top).toFixed(1)}px`;
    const active = activeAt(this.spans, q);
    for (const id of this.active) if (!active.has(id)) this.elements.get(id)?.classList.remove('playing');
    for (const id of active) if (!this.active.has(id)) this.elements.get(id)?.classList.add('playing');
    this.active = active;
    if (spot.system !== this.lastSystem || force) {
      this.lastSystem = spot.system;
      this.follow(spot.top, spot.bottom, playing, force || !playing);
    }
  }

  private follow(top: number, bottom: number, playing: boolean, force: boolean) {
    if (!playing && !force) return;
    if (playing && performance.now() < this.followUntil) return;
    const view = this.scroll;
    const offset = this.pages.getBoundingClientRect().top - view.getBoundingClientRect().top + view.scrollTop;
    const visibleTop = view.scrollTop;
    const visibleBottom = visibleTop + view.clientHeight;
    const inView = top + offset >= visibleTop + 8 && bottom + offset <= visibleBottom - view.clientHeight * 0.15;
    if (inView) return;
    view.scrollTo({ top: Math.max(0, top + offset - view.clientHeight * 0.18), behavior: playing ? 'smooth' : 'auto' });
  }

  /** Show the cursor's line after a seek while paused. */
  reveal() {
    this.followUntil = 0;
    this.lastSystem = -1;
    this.update(this.lastSeconds, false, true);
  }

  private onUserScroll = () => {
    this.followUntil = performance.now() + 2500;
  };

  private onClick = (event: MouseEvent) => {
    if (!this.clock) return;
    const target = event.target as Element;
    let element = target.closest('g.note, g.rest, g.chord');
    if (element?.classList.contains('chord')) element = element.querySelector('g.note');
    let q: number | undefined;
    if (element) q = this.spans.get(element.id)?.[0] ?? this.restQ.get(element.id);
    if (q === undefined) {
      // nearest onset on the clicked line
      const origin = this.pages.getBoundingClientRect();
      const x = event.clientX - origin.left;
      const y = event.clientY - origin.top;
      let best: Anchor | null = null;
      for (const anchor of this.anchors) {
        if (y < anchor.top || y > anchor.bottom) continue;
        if (!best || Math.abs(anchor.x - x) < Math.abs(best.x - x)) best = anchor;
      }
      q = best?.q;
    }
    if (q !== undefined) this.events.onSeek(Math.max(0, this.clock.secondsAtQ(q)));
  };

  private requestLabels(): void {
    if (this.labels) return this.drawLabels();
    this.post({ type: 'labels', ids: [...this.spans.keys()] });
  }

  private drawLabels(): void {
    this.overlay.innerHTML = '';
    if (!this.noteNames) return;
    if (!this.labels) return this.requestLabels();
    const origin = this.pages.getBoundingClientRect();
    const fragment = document.createDocumentFragment();
    for (const [id, [pname, octave, midi]] of Object.entries(this.labels)) {
      const element = this.elements.get(id);
      const head = element?.querySelector('.notehead');
      if (!head) continue;
      const rect = head.getBoundingClientRect();
      const alter = midi - ((octave + 1) * 12 + (STEP[pname] ?? 0));
      const label = document.createElement('span');
      label.className = 'note-label';
      label.textContent = pname.toUpperCase() + (ACCIDENTALS[alter] ?? '');
      label.style.transform = `translate(${(rect.right - origin.left + 1).toFixed(1)}px, ${(rect.top - origin.top - 2).toFixed(1)}px)`;
      fragment.appendChild(label);
    }
    this.overlay.appendChild(fragment);
  }
}
