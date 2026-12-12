export const valueAt = (row, key) => key.split(".").reduce((o, k) => o?.[k], row);
export const isNumber = (x) => typeof x === "number" && Number.isFinite(x);
export const versionCompare = (a, b) => {
  const x = a.split(".").map(Number), y = b.split(".").map(Number);
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    const d = (x[i] || 0) - (y[i] || 0);
    if (d) return d;
  }
  return 0;
};
export const higherIsBetter = (key) => key.endsWith("f1");
export function bestPoint(points, key) {
  return points.reduce((best, p) => !best || (key.endsWith("bias_ms") ? Math.abs(p.raw) < Math.abs(best.raw) : higherIsBetter(key) ? p.raw > best.raw : p.raw < best.raw) ? p : best, null);
}
export function curve(rows, key, axis, options) {
  let last;
  return rows.filter((r) => r.epoch >= options.from && (!options.through || r.epoch <= options.through) && isNumber(valueAt(r, key)) && isNumber(r[axis])).map((r) => {
    const raw = valueAt(r, key);
    last = last === void 0 ? raw : raw / 3 + last * 2 / 3;
    return { ...r, x: r[axis], raw, y: options.smooth ? last : raw };
  });
}
export function segments(run) {
  const groups = /* @__PURE__ */ new Map();
  for (const row of run.rows) {
    const key = row.segment;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  return [...groups].map(([segment, rows]) => ({ ...run, version: rows.at(-1).version ?? run.version, id: run.id + ":" + segment, rows, segment, name: run.name + (groups.size > 1 ? " \xB7 run " + segment : "") }));
}
export function thin(points, width) {
  if (points.length <= width * 2) return points;
  const out = [];
  const size = Math.ceil(points.length / width);
  for (let i = 0; i < points.length; i += size) {
    const b = points.slice(i, i + size);
    let lo = 0, hi = 0;
    for (let j = 1; j < b.length; j++) {
      if (b[j].y < b[lo].y) lo = j;
      if (b[j].y > b[hi].y) hi = j;
    }
    for (const j of [.../* @__PURE__ */ new Set([0, lo, hi, b.length - 1])].sort((a, b2) => a - b2)) out.push(b[j]);
  }
  return out;
}

// Missing historical provenance is unknown, never assumed to mean random weights.
export function initializationLabel(value) {
  if(!value||typeof value!=='object')return 'Initialization not recorded';
  const epoch=Number.isFinite(value.source_epoch)?' · source epoch '+value.source_epoch:'';
  if(value.mode==='random')return 'Fresh random weights';
  if(value.mode==='v14_warm_start')return 'V14 warm start'+epoch;
  if(value.mode==='compatible_checkpoint')return 'Initialized from '+(value.source_model_version?'V'+value.source_model_version+' ':'')+'checkpoint'+epoch;
  return 'Initialization not recorded';
}
