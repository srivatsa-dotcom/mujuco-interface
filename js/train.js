// Training on GitHub Actions from the browser. The user's own token (fine-grained: this repository only,
// Actions + Contents read/write) is kept in this browser's localStorage and sent only to api.github.com.
//
// start(): pushes a new branch train/<id> with job.json + robot/ (the URDF and its meshes), then starts
// .github/workflows/train.yml with job=train/<id>. status(): reads run/status.json from that branch.

const API = 'https://api.github.com';

// owner/repo of this site when served from GitHub Pages (<owner>.github.io/<repo>/), else null
export function siteRepo(loc = location) {
  const m = loc.hostname.match(/^([a-z0-9-]+)\.github\.io$/i), r = loc.pathname.split('/').filter(Boolean)[0];
  return m ? `${m[1]}/${r || m[1] + '.github.io'}` : null;
}

async function gh(token, method, path, body, raw = false) {
  const r = await fetch(API + path, {
    method, body: body && JSON.stringify(body),
    headers: { Authorization: `Bearer ${token}`, Accept: raw ? 'application/vnd.github.raw+json' : 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28' },
  });
  if (r.status === 404 && raw) return null;
  if (!r.ok) {
    const msg = (await r.json().catch(() => ({}))).message || r.statusText;
    if (r.status === 401) throw new Error('GitHub did not accept the token. Paste a new one.');
    if (r.status === 403 || r.status === 404) throw new Error(`GitHub refused (${msg}). The token needs Actions and Contents read/write on this repository.`);
    throw new Error(`GitHub: ${msg}`);
  }
  return raw ? new Uint8Array(await r.arrayBuffer()) : r.status === 204 ? null : r.json();
}

function base64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

// files: [[path, Uint8Array]] of the robot; urdf: its path among them; text: what the user asked for.
export async function start(token, repo, files, urdf, text, task = {}) {
  const total = files.reduce((s, [, b]) => s + b.length, 0);
  if (total > 90e6) throw new Error('The robot files are over 90 MB; GitHub will not take them. Simplify the meshes.');
  const id = (urdf.split('/').pop().replace(/\.urdf$/i, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 24) || 'robot')
    + '-' + Date.now().toString(36);
  const job = 'train/' + id;
  const tree = [];
  for (const [path, bytes] of files) {
    const blob = await gh(token, 'POST', `/repos/${repo}/git/blobs`, { content: base64(bytes), encoding: 'base64' });
    tree.push({ path: 'robot/' + path, mode: '100644', type: 'blob', sha: blob.sha });
  }
  const jobJson = new TextEncoder().encode(JSON.stringify({ robot: 'robot/' + urdf, asked: text, task, created: new Date().toISOString() }, null, 1));
  const jb = await gh(token, 'POST', `/repos/${repo}/git/blobs`, { content: base64(jobJson), encoding: 'base64' });
  tree.push({ path: 'job.json', mode: '100644', type: 'blob', sha: jb.sha });
  const t = await gh(token, 'POST', `/repos/${repo}/git/trees`, { tree });
  const c = await gh(token, 'POST', `/repos/${repo}/git/commits`, { message: `training job: ${text}`.slice(0, 200), tree: t.sha, parents: [] });
  await gh(token, 'POST', `/repos/${repo}/git/refs`, { ref: 'refs/heads/' + job, sha: c.sha });
  const main = (await gh(token, 'GET', `/repos/${repo}`)).default_branch;
  await gh(token, 'POST', `/repos/${repo}/actions/workflows/train.yml/dispatches`, { ref: main, inputs: { job } });
  return job;
}

// -> { state: 'queued'|'training'|'done'|'failed', steps?, target_steps?, error?, url? }
export async function status(token, repo, job) {
  const s = await gh(token, 'GET', `/repos/${repo}/contents/run/status.json?ref=${encodeURIComponent(job)}`, null, true);
  const st = s ? JSON.parse(new TextDecoder().decode(s)) : { state: 'queued' };
  const runs = await gh(token, 'GET', `/repos/${repo}/actions/workflows/train.yml/runs?event=workflow_dispatch&per_page=20`);
  const run = runs.workflow_runs.find(r => r.display_title === `train ${job}`);
  if (run) {
    st.url = run.html_url;
    if (run.status === 'completed' && run.conclusion !== 'success' && st.state !== 'done') st.state = 'failed', st.error ??= `the training job ended: ${run.conclusion}`;
    if (run.status !== 'completed' && st.state === 'queued') st.state = run.status === 'in_progress' ? 'training' : 'queued';
  }
  return st;
}

// The trained policy files from the job branch.
export async function fetchPolicy(token, repo, job) {
  const get = p => gh(token, 'GET', `/repos/${repo}/contents/run/${p}?ref=${encodeURIComponent(job)}`, null, true);
  const [json, onnx] = await Promise.all([get('policy.json'), get('policy.onnx')]);
  if (!json || !onnx) throw new Error('The job has no policy yet.');
  return [['policy.json', json], ['policy.onnx', onnx]];
}
