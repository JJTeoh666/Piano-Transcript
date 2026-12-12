// Talks to the Python server in piano_studio/server.py. The per-launch token arrives in the URL hash.

const params = new URLSearchParams(location.hash.replace(/^#/, ''));
export const token = params.get('t') ?? '';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export async function api<T = any>(name: string, body: object = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/${name}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Studio-Token': token },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError('The Piano Notes Studio engine is not responding.', 0);
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new ApiError(data.error ?? `Request failed (${response.status})`, response.status);
  return data as T;
}

export function mediaUrl(name: string, version: number | string = 0): string {
  return `/media/${name}?t=${encodeURIComponent(token)}&v=${version}`;
}

type Listener = (event: any) => void;

/** Server-Sent Events with automatic reconnect. */
export function connectEvents(listener: Listener, onStatus?: (connected: boolean) => void): () => void {
  let source: EventSource | null = null;
  let closed = false;
  let retry = 0;
  const open = () => {
    if (closed) return;
    source = new EventSource(`/api/events?t=${encodeURIComponent(token)}`);
    source.onopen = () => {
      retry = 0;
      onStatus?.(true);
    };
    source.onmessage = (message) => {
      try {
        listener(JSON.parse(message.data));
      } catch {
        /* ignore malformed */
      }
    };
    source.onerror = () => {
      onStatus?.(false);
      source?.close();
      retry = Math.min(retry + 1, 6);
      setTimeout(open, 250 * 2 ** retry);
    };
  };
  open();
  return () => {
    closed = true;
    source?.close();
  };
}
