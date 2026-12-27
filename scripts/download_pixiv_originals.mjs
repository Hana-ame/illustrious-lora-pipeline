// Download public original artworks of a Pixiv user (default 8968 Tsukiyo) for dataset supplement.
// Step 1: get artwork/original links via the existing Edge CDP 127.0.0.1:9413 Pixiv tab (in-page fetch).
// Step 2: download via path-identical mirror: https://pximg.moonchan.xyz + original URL pathname.
// Usage:
//   node scripts/download_pixiv_originals.mjs [--user 8968] [--mirror https://pximg.moonchan.xyz]
//        [--out data/pixiv_8968_originals] [--manifest data/.state/pixiv_8968_manifest.json]
//        [--concurrency 4] [--limit 0]
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
function arg(name, def) {
  const i = args.indexOf(name);
  return i === -1 ? def : (args[i + 1] ?? def);
}
const USER_ID = arg('--user', '8968');
const MIRROR = arg('--mirror', 'https://pximg.moonchan.xyz').replace(/\/+$/, '');
const OUT_DIR = path.resolve(PROJECT, arg('--out', `data/pixiv_${USER_ID}_originals`));
const MANIFEST = path.resolve(PROJECT, arg('--manifest', `data/.state/pixiv_${USER_ID}_manifest.json`));
const LOG = path.join(PROJECT, 'data', '.state', 'pixiv_download.log');
const CONCURRENCY = Math.max(1, Number(arg('--concurrency', '4')));
const LIMIT = Math.max(0, Number(arg('--limit', '0')));
const CDP = 'http://127.0.0.1:9413';
const CURL = process.platform === 'win32' ? 'curl.exe' : 'curl';
const UA_FALLBACK = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(path.dirname(MANIFEST), { recursive: true });
const sleep = ms => new Promise(r => setTimeout(r, ms));
function log(...a) {
  const s = `[${new Date().toISOString()}] ${a.join(' ')}`;
  console.log(s);
  try { fs.appendFileSync(LOG, s + '\n'); } catch {}
}
function writeJsonAtomic(file, obj) {
  const tmp = file + '.tmp';
  fs.writeFileSync(tmp, JSON.stringify(obj, null, 2), 'utf8');
  try { fs.renameSync(tmp, file); } catch { fs.copyFileSync(tmp, file); fs.unlinkSync(tmp); }
}
function loadManifest() {
  if (fs.existsSync(MANIFEST)) {
    try { return JSON.parse(fs.readFileSync(MANIFEST, 'utf8')); } catch {}
  }
  return { userId: USER_ID, userUrl: `https://www.pixiv.net/en/users/${USER_ID}/artworks`, created: new Date().toISOString(), artworks: {}, pages: {} };
}
function magicOk(file) {
  try {
    const st = fs.statSync(file);
    if (st.size < 1000) return false;
    const fd = fs.openSync(file, 'r');
    const b = Buffer.alloc(16);
    fs.readSync(fd, b, 0, 16, 0);
    fs.closeSync(fd);
    const hex = b.toString('hex');
    return hex.startsWith('89504e47') || hex.startsWith('ffd8ff') || hex.startsWith('47494638') || hex.startsWith('52494646') || hex.startsWith('504b');
  } catch { return false; }
}
function sha256File(file) {
  return new Promise((resolve, reject) => {
    const h = crypto.createHash('sha256');
    const s = fs.createReadStream(file);
    s.on('data', d => h.update(d));
    s.on('end', () => resolve(h.digest('hex')));
    s.on('error', reject);
  });
}
function buildMirrorUrl(originalUrl) {
  const u = new URL(originalUrl);
  return MIRROR + u.pathname + u.search;
}

async function getContextFromExistingTab() {
  const ver = await (await fetch(CDP + '/json/version')).json();
  const ws = new WebSocket(ver.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); });
  let nextId = 1; const pending = new Map();
  ws.addEventListener('message', ev => {
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); clearTimeout(p.t); m.error ? p.j(new Error(JSON.stringify(m.error))) : p.r(m.result); }
  });
  const send = (method, params = {}, sessionId, timeoutMs = 30000) => {
    const id = nextId++; const p = { id, method, params }; if (sessionId) p.sessionId = sessionId;
    ws.send(JSON.stringify(p));
    return new Promise((r, j) => { const t = setTimeout(() => { pending.delete(id); j(new Error('timeout ' + method)); }, timeoutMs); pending.set(id, { r, j, t }); });
  };
  let sessionId = '';
  let targetId = '';
  try {
    const { targetInfos } = await send('Target.getTargets');
    const page = targetInfos.find(t => t.type === 'page' && /pixiv\.net/.test(t.url));
    if (!page) throw new Error('no existing Pixiv tab found on CDP 9413');
    targetId = page.targetId;
    const att = await send('Target.attachToTarget', { targetId, flatten: true });
    sessionId = att.sessionId;
    await send('Runtime.enable', {}, sessionId);
    const uaRes = await send('Runtime.evaluate', { expression: 'navigator.userAgent', returnByValue: true }, sessionId);
    const evalPage = async (expression, timeoutMs = 180000) => {
      const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, sessionId, timeoutMs);
      if (r.exceptionDetails) throw new Error('page eval exception: ' + JSON.stringify(r.exceptionDetails).slice(0, 500));
      return r.result?.value;
    };
    return { ua: uaRes?.result?.value || UA_FALLBACK, sourceTabUrl: page.url, evalPage, cleanup: async () => { try { await send('Target.detachFromTarget', { sessionId }); } catch {} ws.close(); } };
  } catch (e) {
    if (sessionId) { try { await send('Target.detachFromTarget', { sessionId }); } catch {} }
    ws.close();
    throw e;
  }
}

async function fetchLinksViaCDP(ctx) {
  const expr = `(async()=>{
    const userId = ${JSON.stringify(USER_ID)};
    const allRes = await fetch('/ajax/user/' + userId + '/profile/all?lang=en', {credentials:'include'});
    const all = await allRes.json();
    const ids = [...new Set([...Object.keys(all.body?.illusts || {}), ...Object.keys(all.body?.manga || {})])];
    async function one(id) {
      try {
        const a = await (await fetch('/ajax/illust/' + id + '?lang=en', {credentials:'include'})).json();
        const p = await (await fetch('/ajax/illust/' + id + '/pages?lang=en', {credentials:'include'})).json();
        const b = a.body || {};
        const pages = (p.body || []).map((pg, idx) => ({
          page: idx,
          original: pg.urls?.original || null,
          width: pg.width || null,
          height: pg.height || null,
        }));
        return {
          id, title: b.illustTitle || '', illustType: b.illustType, xRestrict: b.xRestrict, sl: b.sl,
          pageCount: b.pageCount, createDate: b.createDate,
          tags: (b.tags?.tags || []).map(t => t.tag),
          pages,
        };
      } catch (e) { return { id, error: String(e && e.message || e), pages: [] }; }
    }
    const metas = new Array(ids.length);
    let cursor = 0;
    async function worker() {
      while (true) {
        const i = cursor++;
        if (i >= ids.length) return;
        metas[i] = await one(ids[i]);
      }
    }
    await Promise.all(Array.from({length: Math.min(6, ids.length || 1)}, worker));
    const loggedIn = !!document.querySelector('a[href*="/bookmarks"]') || !!document.querySelector('a[href*="upload.php"]');
    return JSON.stringify({
      listedIds: ids, metas, loggedIn,
      listingNotice: loggedIn
        ? 'Pixiv tab appears logged in; profile/all listed ' + ids.length + ' artworks.'
        : 'Pixiv tab appears logged out; profile/all listed ' + ids.length + ' artworks. Login/R18-hidden works may require logging in.',
    });
  })()`;
  const raw = await ctx.evalPage(expr, 240000);
  if (typeof raw !== 'string') throw new Error('unexpected CDP result type: ' + typeof raw);
  return JSON.parse(raw);
}

function runCurl(cargs, timeoutMs = 180000) {
  return new Promise((resolve) => {
    const child = spawn(CURL, cargs, { windowsHide: true });
    let stdout = '', stderr = '';
    const timer = setTimeout(() => { try { child.kill(); } catch {} }, timeoutMs);
    child.stdout.on('data', d => { stdout += d.toString('utf8'); });
    child.stderr.on('data', d => { stderr += d.toString('utf8'); });
    child.on('close', code => { clearTimeout(timer); resolve({ code, stdout, stderr }); });
    child.on('error', err => { clearTimeout(timer); resolve({ code: -1, stdout, stderr: String(err) }); });
  });
}

async function downloadFile(mirrorUrl, dest, ctx) {
  const tmp = dest + '.part';
  try { fs.rmSync(tmp, { force: true }); } catch {}
  const cargs = ['-sS', '--max-time', '300', '--retry', '3', '--retry-delay', '3', '-L',
    '-H', `User-Agent: ${ctx.ua}`, '-H', 'Referer: https://www.pixiv.net/',
    '-o', tmp, '-w', '%{http_code} %{size_download} %{content_type}', mirrorUrl];
  const r = await runCurl(cargs, 320000);
  const parts = r.stdout.trim().split(/\s+/);
  const code = Number(parts[0]);
  if (r.code !== 0 || code !== 200) {
    try { fs.rmSync(tmp, { force: true }); } catch {}
    return { ok: false, error: `curl=${r.code} http=${code} ${r.stderr.slice(0, 200)}` };
  }
  const st = fs.statSync(tmp);
  if (st.size < 1000 || !magicOk(tmp)) {
    try { fs.rmSync(tmp, { force: true }); } catch {}
    return { ok: false, error: `bad image bytes=${st.size}` };
  }
  try { fs.rmSync(dest, { force: true }); } catch {}
  fs.renameSync(tmp, dest);
  return { ok: true, bytes: st.size, contentType: parts.slice(2).join(' '), sha256: await sha256File(dest) };
}

async function mapLimit(items, limit, fn) {
  const results = new Array(items.length);
  let next = 0;
  async function worker() {
    while (true) {
      const i = next++;
      if (i >= items.length) return;
      results[i] = await fn(items[i], i);
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return results;
}

function extFromUrl(url) {
  try {
    const p = new URL(url).pathname;
    const m = p.match(/\.(jpe?g|png|gif|webp|zip)$/i);
    return m ? m[1].toLowerCase() : 'bin';
  } catch { return 'bin'; }
}
function safeName(s) { return String(s).replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').slice(0, 120); }

async function main() {
  log(`START user=${USER_ID} mirror=${MIRROR} links=CDP concurrency=${CONCURRENCY} limit=${LIMIT || 'all'}`);
  const manifest = loadManifest();
  manifest.userId = USER_ID;
  manifest.userUrl = `https://www.pixiv.net/en/users/${USER_ID}/artworks`;
  manifest.mirror = MIRROR;
  manifest.updated = new Date().toISOString();

  const ctx = await getContextFromExistingTab();
  log(`CDP attached: sourceTab=${ctx.sourceTabUrl}`);
  let links;
  try {
    links = await fetchLinksViaCDP(ctx);
  } finally {
    await ctx.cleanup();
  }
  const ids = links.listedIds || [];
  manifest.sourceTabUrl = ctx.sourceTabUrl;
  manifest.listedAt = new Date().toISOString();
  manifest.listedIds = ids;
  manifest.loggedIn = !!links.loggedIn;
  manifest.listingNotice = links.listingNotice;
  manifest.loggedOutNotice = links.loggedIn ? null : links.listingNotice;
  log(`CDP profile/all listed ${ids.length} artwork ids; metadata=${links.metas.length}`);

  const workIds = LIMIT ? ids.slice(0, LIMIT) : ids;
  const allowed = new Set(workIds);
  const metas = (links.metas || []).filter(m => allowed.has(m.id));
  for (const m of metas) {
    manifest.artworks[m.id] = { ...m, pages: undefined };
    if (m.error) log(`META FAIL id=${m.id}: ${m.error}`);
  }

  const jobs = [];
  for (const m of metas) {
    for (const pg of m.pages || []) {
      if (!pg.original) continue;
      const ext = extFromUrl(pg.original);
      const fname = `pixiv_${USER_ID}_${m.id}_p${pg.page}.${ext}`;
      jobs.push({ id: m.id, page: pg.page, originalUrl: pg.original, mirrorUrl: buildMirrorUrl(pg.original), fname, width: pg.width, height: pg.height });
    }
  }
  log(`download jobs=${jobs.length} across ${metas.length} artworks; mirror=${MIRROR}`);

  let downloaded = 0, skipped = 0, failed = 0, totalBytes = 0;
  await mapLimit(jobs, CONCURRENCY, async (job) => {
    const dest = path.join(OUT_DIR, safeName(job.fname));
    const key = `${job.id}_p${job.page}`;
    const prev = manifest.pages[key];
    if (prev && prev.bytes && fs.existsSync(dest) && fs.statSync(dest).size === prev.bytes && magicOk(dest)) {
      skipped++;
      totalBytes += prev.bytes;
      manifest.pages[key] = { ...prev, file: path.relative(PROJECT, dest).replace(/\\/g, '/'), originalUrl: job.originalUrl, mirrorUrl: job.mirrorUrl };
      log(`SKIP ${job.fname} (${prev.bytes} bytes)`);
      return;
    }
    const res = await downloadFile(job.mirrorUrl, dest, ctx);
    if (res.ok) {
      downloaded++;
      totalBytes += res.bytes;
      manifest.pages[key] = {
        artworkId: job.id, page: job.page, file: path.relative(PROJECT, dest).replace(/\\/g, '/'),
        originalUrl: job.originalUrl, mirrorUrl: job.mirrorUrl,
        bytes: res.bytes, width: job.width, height: job.height,
        contentType: res.contentType, sha256: res.sha256, downloadedAt: new Date().toISOString(),
      };
      log(`OK ${job.fname} ${res.bytes} bytes`);
    } else {
      failed++;
      manifest.pages[key] = { artworkId: job.id, page: job.page, originalUrl: job.originalUrl, mirrorUrl: job.mirrorUrl, error: res.error };
      log(`FAIL ${job.fname}: ${res.error}`);
    }
    await sleep(80);
  });

  manifest.updated = new Date().toISOString();
  manifest.summary = {
    listedArtworks: ids.length, attemptedArtworks: workIds.length,
    jobs: jobs.length, downloaded, skipped, failed, totalBytes,
    outputDir: path.relative(PROJECT, OUT_DIR).replace(/\\/g, '/'),
    mirror: MIRROR,
  };
  writeJsonAtomic(MANIFEST, manifest);
  log(`DONE downloaded=${downloaded} skipped=${skipped} failed=${failed} totalBytes=${totalBytes}`);
  console.log(JSON.stringify(manifest.summary, null, 2));
  process.exit(failed ? 1 : 0);
}
main().catch(e => { log('FATAL ' + (e.stack || e.message)); process.exit(1); });