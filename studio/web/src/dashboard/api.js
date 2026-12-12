// Dashboard data comes from the studio server (GET, with the per-launch token).
import { token } from '../lib/api';

export function dashFetch(path, init = {}) {
  return fetch(`/api/dash/${path}`, { ...init, headers: { ...(init.headers || {}), 'X-Studio-Token': token } });
}

/** Theme colour from the app's CSS variables (charts follow light/dark). */
export function ink(name, fallback = '#536b7d') {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}
