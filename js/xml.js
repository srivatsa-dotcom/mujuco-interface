// Small helpers shared by the format adapters. Pure: no browser globals except DOMParser,
// which the tests provide with @xmldom/xmldom.

export function parseXml(text) {
  text = String(text).replace(/^[\uFEFF\s]+/, '');     // Gazebo accepts blank lines / BOM before <?xml ?>, DOMParser does not
  let err = null;
  // the errorHandler option is for xmldom in the tests (strict like browsers); browsers ignore it and report a <parsererror>
  const d = new DOMParser({ errorHandler: (lvl, msg) => { err = err || msg; } }).parseFromString(text, 'application/xml');
  const pe = d.getElementsByTagName('parsererror')[0];
  if (pe || err || !d.documentElement) {
    const t = pe ? pe.textContent || '' : String(err || '');
    const m = t.match(/error on line[^\n]*?(?=Below|$)/i);
    throw new Error(m ? m[0].trim() : 'XML parse error' + (err ? ': ' + err : ''));
  }
  return d;
}

// 'sdf' for Gazebo worlds/models, 'mjcf' for MuJoCo, null for anything else
export function detectFormat(doc) {
  const r = doc.documentElement.tagName;
  return r === 'mujoco' ? 'mjcf' : (r === 'sdf' || r === 'world') ? 'sdf' : null;
}

export const els = (e, tag) => { const o = []; for (let c = e && e.firstChild; c; c = c.nextSibling) if (c.nodeType === 1 && (!tag || c.tagName === tag)) o.push(c); return o; };
export const el = (e, tag) => els(e, tag)[0] || null;
export const txt = (e, tag, def = null) => { const c = el(e, tag); const t = c && c.textContent.trim(); return t ? t : def; };
export const nums = (s, n, def) => { if (s == null) return def; const v = String(s).trim().split(/\s+/).map(Number); if (v.some(x => !Number.isFinite(x)) || (n && v.length < n)) return def; return n ? v.slice(0, n) : v; };
export const fmt = v => { let s = Number(v).toFixed(6).replace(/\.?0+$/, ''); return (s === '-0' || s === '') ? '0' : s; };
export const fmtList = a => a.map(fmt).join(' ');
export const xmlEsc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---- rotations. Quaternions are [w, x, y, z] (MuJoCo order). RPY is SDF's: R = Rz(yaw) Ry(pitch) Rx(roll).
export const QI = [1, 0, 0, 0];
export function qmul(a, b) {
  return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
}
export function qnorm(q) { const n = Math.hypot(...q); return n > 1e-12 ? q.map(x => x / n) : [...QI]; }
export function qaxis(axis, a) { const n = Math.hypot(...axis) || 1, s = Math.sin(a / 2) / n; return [Math.cos(a / 2), axis[0] * s, axis[1] * s, axis[2] * s]; }
export function rpyToQuat([r, p, y]) { return qmul(qaxis([0, 0, 1], y), qmul(qaxis([0, 1, 0], p), qaxis([1, 0, 0], r))); }
export function quatToRpy(q) {
  const [w, x, y, z] = qnorm(q);
  const sp = 2 * (w * y - z * x);
  return [Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
    Math.abs(sp) >= 1 ? Math.sign(sp) * Math.PI / 2 : Math.asin(sp),
    Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))];
}
export function qrot(q, v) {
  const [w, x, y, z] = q, p = qmul(qmul(q, [0, ...v]), [w, -x, -y, -z]);
  return [p[1], p[2], p[3]];
}
export function quatFromMat(m) {        // m: rows of a 3x3 rotation matrix
  const [[a, b, c], [d, e, f], [g, h, i]] = m, t = a + e + i;
  let q;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; q = [s / 4, (h - f) / s, (c - g) / s, (d - b) / s]; }
  else if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; q = [(h - f) / s, s / 4, (b + d) / s, (c + g) / s]; }
  else if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; q = [(c - g) / s, (b + d) / s, s / 4, (f + h) / s]; }
  else { const s = Math.sqrt(1 + i - a - e) * 2; q = [(d - b) / s, (c + g) / s, (f + h) / s, s / 4]; }
  return qnorm(q);
}
// shortest rotation taking +Z onto v
export function quatZto(v) {
  const n = Math.hypot(...v); if (n < 1e-12) return [...QI];
  const [x, y, z] = v.map(c => c / n);
  if (z < -1 + 1e-9) return [0, 1, 0, 0];
  return qnorm([1 + z, -y, x, 0]);
}
// pose = {pos:[3], quat:[4]}; compose(a, b) = b expressed in a's parent frame
export const compose = (a, b) => ({ pos: qrot(a.quat, b.pos).map((v, i) => v + a.pos[i]), quat: qnorm(qmul(a.quat, b.quat)) });
export const isIdentity = q => Math.abs(Math.abs(q[0]) - 1) < 1e-9;
// SDF-style 6-number pose -> {pos, quat}, and back
export const pose6ToPQ = p => ({ pos: p.slice(0, 3), quat: rpyToQuat(p.slice(3, 6)) });
export const pqToPose6 = ({ pos, quat }) => [...pos, ...quatToRpy(quat)];
