// Web Audio playback. Seeking restarts a buffer source (instant); the position comes from the
// audio clock, and one requestAnimationFrame loop feeds every cursor while playing.

type TickListener = (seconds: number, playing: boolean) => void;
type StateListener = (state: PlayerState) => void;

export interface PlayerState {
  playing: boolean;
  loading: boolean;
  url: string | null;
  duration: number;
  error: string | null;
}

export class Player {
  private ctx: AudioContext | null = null;
  private output: GainNode | null = null;
  private buffers = new Map<string, Promise<AudioBuffer>>();
  private buffer: AudioBuffer | null = null;
  private node: AudioBufferSourceNode | null = null;
  private startedAt = 0;
  private offset = 0;
  private frame = 0;
  private ticks = new Set<TickListener>();
  private listeners = new Set<StateListener>();
  private volume = 0.7;
  private gainDb = 0;
  private loadToken = 0;
  /** Length of the piece; the cursor can move without audio (e.g. a result with no recording). */
  timelineDuration = 0;
  state: PlayerState = { playing: false, loading: false, url: null, duration: 0, error: null };

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext({ latencyHint: 'interactive' });
      this.output = this.ctx.createGain();
      this.output.connect(this.ctx.destination);
      this.applyGain();
    }
    return this.ctx;
  }

  private applyGain() {
    if (this.output && this.ctx) {
      const value = this.volume * 10 ** (this.gainDb / 20);
      this.output.gain.setTargetAtTime(value, this.ctx.currentTime, 0.015);
    }
  }

  setVolume(percent: number) {
    this.volume = Math.max(0, Math.min(100, percent)) / 100;
    this.applyGain();
  }

  setGain(db: number) {
    this.gainDb = Math.max(0, Math.min(24, db));
    this.applyGain();
  }

  onTick(listener: TickListener): () => void {
    this.ticks.add(listener);
    listener(this.position(), this.state.playing);
    return () => this.ticks.delete(listener);
  }

  subscribe(listener: StateListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private setState(changes: Partial<PlayerState>) {
    this.state = { ...this.state, ...changes };
    for (const listener of this.listeners) listener(this.state);
  }

  private notify() {
    const now = this.position();
    for (const listener of this.ticks) listener(now, this.state.playing);
  }

  get duration(): number {
    return this.buffer?.duration ?? this.timelineDuration;
  }

  position(): number {
    if (this.state.playing && this.ctx) {
      return Math.min(this.offset + (this.ctx.currentTime - this.startedAt), this.duration);
    }
    return this.offset;
  }

  private load(url: string): Promise<AudioBuffer> {
    let pending = this.buffers.get(url);
    if (!pending) {
      const ctx = this.ensureContext();
      pending = fetch(url)
        .then((response) => {
          if (!response.ok) throw new Error(`Cannot load audio (${response.status})`);
          return response.arrayBuffer();
        })
        .then((data) => ctx.decodeAudioData(data));
      pending.catch(() => this.buffers.delete(url));
      this.buffers.set(url, pending);
    }
    return pending;
  }

  /** Preload without switching (e.g. right after a result arrives). */
  preload(url: string) {
    this.load(url).catch(() => undefined);
  }

  forget(prefix: string) {
    for (const key of [...this.buffers.keys()]) if (key.startsWith(prefix)) this.buffers.delete(key);
  }

  /** Switch what is heard, keeping the position (and playing on if it was playing). */
  async setSource(url: string | null): Promise<void> {
    const token = ++this.loadToken;
    const wasPlaying = this.state.playing;
    const at = this.position();
    this.stopNode();
    if (!url) {
      this.buffer = null;
      this.offset = at;
      this.setState({ url: null, playing: false, loading: false, duration: this.timelineDuration });
      return;
    }
    this.setState({ url, loading: true, error: null, playing: false });
    try {
      const buffer = await this.load(url);
      if (token !== this.loadToken) return;
      this.buffer = buffer;
      this.offset = Math.min(at, buffer.duration);
      this.setState({ loading: false, duration: buffer.duration });
      if (wasPlaying) this.play();
      else this.notify();
    } catch (error) {
      if (token !== this.loadToken) return;
      this.buffer = null;
      this.setState({ loading: false, error: String((error as Error).message ?? error) });
    }
  }

  private stopNode() {
    if (this.node) {
      if (this.state.playing && this.ctx) this.offset = this.position();
      this.node.onended = null;
      try {
        this.node.stop();
      } catch {
        /* already stopped */
      }
      this.node.disconnect();
      this.node = null;
    }
    cancelAnimationFrame(this.frame);
  }

  play() {
    if (!this.buffer) return;
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') void ctx.resume();
    this.stopNode();
    if (this.offset >= this.buffer.duration - 0.05) this.offset = 0;
    const node = ctx.createBufferSource();
    node.buffer = this.buffer;
    node.connect(this.output!);
    node.onended = () => {
      if (this.node === node) {
        this.offset = this.buffer?.duration ?? 0;
        this.node = null;
        this.setState({ playing: false });
        this.notify();
      }
    };
    this.startedAt = ctx.currentTime + 0.01;
    node.start(this.startedAt, this.offset);
    this.node = node;
    this.setState({ playing: true });
    const loop = () => {
      this.notify();
      if (this.state.playing) this.frame = requestAnimationFrame(loop);
    };
    this.frame = requestAnimationFrame(loop);
  }

  pause() {
    if (!this.state.playing) return;
    this.stopNode();
    this.setState({ playing: false });
    this.notify();
  }

  toggle() {
    if (this.state.playing) this.pause();
    else this.play();
  }

  seek(seconds: number) {
    const target = Math.max(0, Math.min(seconds, this.duration || seconds));
    if (this.state.playing) {
      this.stopNode();
      this.offset = target;
      this.play();
    } else {
      this.offset = target;
      this.notify();
    }
  }

  reset() {
    ++this.loadToken;
    this.stopNode();
    this.buffer = null;
    this.offset = 0;
    this.buffers.clear();
    this.setState({ playing: false, loading: false, url: null, duration: 0, error: null });
    this.notify();
  }
}

export const player = new Player();
