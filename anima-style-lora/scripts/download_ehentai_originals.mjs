// Download all original images of an e-hentai gallery using the per-image "Download original" link.
// Usage: node scripts/download_ehentai_originals.mjs [--limit N] [--proxy http://127.0.0.1:10809] [--concurrency 3] [--refresh-gallery]
// Cookies + UA are read from local Edge CDP 127.0.0.1:9413 (direct).
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT = path.resolve(__dirname, '..');
const OUT_DIR = path.join(PROJECT, 'data', '00_raw_original');
const STATE_DIR = path.join(PROJECT, 'data', '.state');
const MANIFEST = path.join(STATE_DIR, 'ehentai_originals_manifest.json');
const LOG = path.join(STATE_DIR, 'ehentai_download.log');
const GALLERY_ID = '3079737';
const GALLERY_TOKEN = 'f615f34ce7';
const GALLERY_URL = `https://e-hentai.org/g/${GALLERY_ID}/${GALLERY_TOKEN}/`;
const CDP = 'http://127.0.0.1:9413';
const UA_FALLBACK = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

const args = process.argv.slice(2);
function arg(name, def) {
  const i = args.indexOf(name);
  if (i === -1) return def;
  return args[i + 1] ?? def;
}
const LIMIT = Number(arg('--limit', '0')) || 0;
const PROXY = arg('--proxy', 'http://127.0.0.1:10809');
const CONCURRENCY = Math.max(1, Number(arg('--concurrency', '3')));
const REFRESH_GALLERY = args.includes('--refresh-gallery');
const MAX_RETRY = 5;

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(STATE_DIR, { recursive: true });

function log(...a) {
  const s = `[${new Date().toISOString()}] ${a.join(' ')}`;
  console.log(s);
  try { fs.appendFileSync(LOG, s + '\n'); } catch {}
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
function safeName(s) {
  return s.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').replace(/\s+/g, '_').slice(0, 180);
}
function isImageFile(file) {
  try {
    const st = fs.statSync(file);
    if (st.size < 1000) return false;
    const fd = fs.openSync(file, 'r');
    const buf = Buffer.alloc(16);
    fs.readSync(fd, buf, 0, 16, 0);
    fs.closeSync(fd);
    const hex = buf.toString('hex');
    return hex.startsWith('89504e47') || hex.startsWith('ffd8ff') || hex.startsWith('47494638') || hex.startsWith('52494646');
  } catch { return false; }
}
function loadManifest() {
  if (fs.existsSync(MANIFEST)) {
    try { return JSON.parse(fs.readFileSync(MANIFEST, 'utf8')); } catch {}
  }
  return { galleryId: GALLERY_ID, token: GALLERY_TOKEN, galleryUrl: GALLERY_URL, created: new Date().toISOString(), galleryLinks: [], images: {} };
}
function saveManifest(m) {
  m.updated = new Date().toISOString();
  const tmp = MANIFEST + '.tmp';
  fs.writeFileSync(tmp, JSON.stringify(m, null, 2), 'utf8');
  try { fs.renameSync(tmp, MANIFEST); } catch { fs.copyFileSync(tmp, MANIFEST); fs.unlinkSync(tmp); }
}

// ---- CDP cookies ----
async function getCookiesFromCDP() {
  const ver = await (await fetch(CDP + '/json/version')).json();
  const ws = new WebSocket(ver.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); });
  let nextId = 1; const pending = new Map();
  ws.addEventListener('message', ev => {
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); clearTimeout(p.t); m.error ? p.j(new Error(JSON.stringify(m.error))) : p.r(m.result); }
  });
  const send = (method, params = {}, sessionId, timeoutMs = 20000) => {
    const id = nextId++; const p = { id, method, params }; if (sessionId) p.sessionId = sessionId;
    ws.send(JSON.stringify(p));
    return new Promise((r, j) => { const t = setTimeout(() => { pending.delete(id); j(new Error('timeout ' + method)); }, timeoutMs); pending.set(id, { r, j, t }); });
  };
  let targetId = '';
  try {
    ({ targetId } = await send('Target.createTarget', { url: 'about:blank' }));
    const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
    await send('Runtime.enable', {}, sessionId);
    await send('Network.enable', {}, sessionId);
    const cookiesRes = await send('Network.getAllCookies', {}, sessionId);
    const uaRes = await send('Runtime.evaluate', { expression: 'navigator.userAgent', returnByValue: true }, sessionId);
    const cookies = (cookiesRes.cookies || []).filter(c => /(^|\.)e-hentai\.org$|(^|\.)exhentai\.org$/.test(c.domain));
    return { ua: uaRes?.result?.value || UA_FALLBACK, cookies };
  } finally {
    if (targetId) await send('Target.closeTarget', { targetId }).catch(() => {});
    ws.close();
  }
}
function writeCookieJar(cookies, file) {
  const lines = ['# Netscape HTTP Cookie File'];
  for (const c of cookies) {
    const domain = c.domain || 'e-hentai.org';
    const includeSub = domain.startsWith('.') ? 'TRUE' : 'FALSE';
    const secure = c.secure ? 'TRUE' : 'FALSE';
    const expires = c.expires && c.expires > 0 ? Math.floor(c.expires) : 2147483647;
    lines.push([domain, includeSub, c.path || '/', secure, expires, c.name, c.value].join('\t'));
  }
  fs.writeFileSync(file, lines.join('\n') + '\n', 'utf8');
}

// ---- curl ----
async function curlText(url, referer, ctx) {
  const cargs = ['-sS', '--max-time', '90', '-x', ctx.proxy, '-L', '-b', ctx.cookieJar, '-H', `User-Agent: ${ctx.ua}`];
  if (referer) cargs.push('-H', `Referer: ${referer}`);
  cargs.push('-w', '\n__HTTP__%{http_code}', url);
  const { stdout } = await execFileAsync('curl.exe', cargs, { encoding: 'utf8', maxBuffer: 30 * 1024 * 1024, timeout: 100000 });
  const idx = stdout.lastIndexOf('\n__HTTP__');
  if (idx === -1) return { status: 0, body: stdout };
  return { status: Number(stdout.slice(idx + 9).trim()), body: stdout.slice(0, idx) };
}
async function curlBinary(url, referer, outFile, ctx) {
  const tmp = outFile + '.part';
  try { fs.rmSync(tmp, { force: true }); } catch {}
  const cargs = ['-sS', '--max-time', '300', '--retry', '2', '--retry-delay', '3', '-x', ctx.proxy, '-L', '-b', ctx.cookieJar, '-H', `User-Agent: ${ctx.ua}`];
  if (referer) cargs.push('-H', `Referer: ${referer}`);
  cargs.push('-o', tmp, '-w', '%{http_code} %{size_download} %{content_type}', url);
  const { stdout } = await execFileAsync('curl.exe', cargs, { encoding: 'utf8', maxBuffer: 1024 * 1024, timeout: 320000 });
  const [statusStr, sizeStr, ...ct] = stdout.trim().split(/\s+/);
  const status = Number(statusStr || 0);
  const size = Number(sizeStr || 0);
  const contentType = ct.join(' ');
  if (status !== 200 || !/^image\//i.test(contentType) || size < 1000 || !isImageFile(tmp)) {
    try { fs.rmSync(tmp, { force: true }); } catch {}
    throw new Error(`bad download status=${status} size=${size} ct=${contentType}`);
  }
  try { fs.rmSync(outFile, { force: true }); } catch {}
  fs.renameSync(tmp, outFile);
  return { size, contentType };
}

// ---- parse ----
function parseGalleryLinks(html) {
  const hrefs = [...html.matchAll(/href="(https:\/\/e-hentai\.org\/s\/[^"]+)"/g)].map(m => m[1].replace(/&amp;/g, '&'));
  return [...new Set(hrefs)];
}
function parseImagePage(html) {
  const m = html.match(/<a[^>]+href="([^"]+)"[^>]*>\s*Download original(?:\s+([0-9]+)\s*x\s*([0-9]+)\s+(?:([0-9.]+)\s*(KiB|MiB)))?/i);
  if (m) {
    const url = m[1].replace(/&amp;/g, '&');
    if (/\/fullimg\//.test(url)) {
      let bytes = null;
      if (m[4] && m[5]) bytes = Math.round(Number(m[4]) * (m[5].toLowerCase() === 'mib' ? 1024 * 1024 : 1024));
      let base = decodeURIComponent(url.split('/').pop().split('?')[0]);
      base = safeName(base);
      return { origUrl: url, origName: base, width: m[2] ? Number(m[2]) : null, height: m[3] ? Number(m[3]) : null, approxBytes: bytes, source: 'download_original' };
    }
  }
  // Some pages have no "Download original" link because the displayed #img is already the original (xres=org) or only one version exists.
  const imgRe = /<img[^>]*\bid=["']img["'][^>]*>/i;
  const imgTag = (html.match(imgRe) || [])[0];
  if (!imgTag) return null;
  const srcM = imgTag.match(/\bsrc=["']([^"']+)["']/i);
  if (!srcM) return null;
  let url = srcM[1].replace(/&amp;/g, '&');
  if (url.startsWith('//')) url = 'https:' + url;
  if (url.startsWith('/')) url = 'https://e-hentai.org' + url;
  let base = decodeURIComponent(url.split('/').pop().split('?')[0]);
  base = safeName(base);
  const styleM = imgTag.match(/width:\s*(\d+)px;\s*height:\s*(\d+)px/i);
  let w = styleM ? Number(styleM[1]) : null;
  let h = styleM ? Number(styleM[2]) : null;
  const infoM = html.match(/([^\s:<>"]+\.(?:png|jpe?g|gif|webp))\s*::\s*(\d+)\s*x\s*(\d+)\s*::\s*([0-9.]+)\s*(KiB|MiB)/i);
  if (!w && infoM) { w = Number(infoM[2]); h = Number(infoM[3]); }
  const bytes = infoM ? Math.round(Number(infoM[4]) * (infoM[5].toLowerCase() === 'mib' ? 1024 * 1024 : 1024)) : null;
  return { origUrl: url, origName: base, width: w, height: h, approxBytes: bytes, source: /xres=org/i.test(url) ? 'img_xres_org' : 'img_fallback' };
}
function pageNumberFromUrl(u) {
  const m = u.match(/-(\d+)\/?$/);
  return m ? Number(m[1]) : 0;
}

async function main() {
  log(`START limit=${LIMIT || 'all'} proxy=${PROXY} concurrency=${CONCURRENCY}`);
  const manifest = loadManifest();
  const ctx = { proxy: PROXY, ua: UA_FALLBACK, cookieJar: path.join(os.tmpdir(), `eh_cookies_${process.pid}.txt`) };
  try {
    const ck = await getCookiesFromCDP();
    ctx.ua = ck.ua;
    writeCookieJar(ck.cookies, ctx.cookieJar);
    log(`CDP cookies: ${ck.cookies.length}`);
  } catch (e) {
    log(`WARN CDP cookies failed: ${e.message}; continue without cookie jar`);
    ctx.cookieJar = path.join(os.tmpdir(), `eh_cookies_empty_${process.pid}.txt`);
    fs.writeFileSync(ctx.cookieJar, '# Netscape HTTP Cookie File\n');
  }

  // 1) gallery pages
  let links = [];
  if (!REFRESH_GALLERY && Array.isArray(manifest.galleryLinks) && manifest.galleryLinks.length >= 400) {
    links = manifest.galleryLinks.slice();
    log(`gallery links from cache: ${links.length}`);
  } else {
    const set = new Set();
    for (let p = 0; p < 20; p++) {
      const url = `${GALLERY_URL}?p=${p}`;
      let ok = false;
      for (let attempt = 1; attempt <= MAX_RETRY; attempt++) {
        try {
          const r = await curlText(url, GALLERY_URL, ctx);
          if (r.status === 200) {
            const ls = parseGalleryLinks(r.body);
            if (ls.length === 0) { log(`gallery page ${p}: 0 links, stop`); ok = true; break; }
            let added = 0;
            for (const u of ls) if (!set.has(u)) { set.add(u); added++; }
            log(`gallery page ${p}: ${ls.length} links (+${added}), total=${set.size}`);
            ok = true;
            await sleep(800 + Math.random() * 300);
            break;
          } else {
            log(`gallery page ${p} attempt ${attempt}: HTTP ${r.status}`);
          }
        } catch (e) { log(`gallery page ${p} attempt ${attempt}: ${e.message}`); }
        await sleep(5000 * attempt);
      }
      if (!ok) throw new Error(`gallery page ${p} failed`);
      if (set.size >= 435) break;
    }
    links = [...set];
    manifest.galleryLinks = links;
    saveManifest(manifest);
  }
  links.sort((a, b) => pageNumberFromUrl(a) - pageNumberFromUrl(b));
  log(`TOTAL gallery image pages: ${links.length}; first=${links[0]} last=${links[links.length - 1]}`);
  if (links.length < 400) throw new Error('too few gallery links; abort');
  let targets = links;
  if (LIMIT) targets = links.slice(0, LIMIT);

  // 2) pages + downloads pipelined
  const queue = [];
  const waiters = [];
  let crawling = true;
  function wake() { while (waiters.length && queue.length) { const r = waiters.shift(); r(queue.shift()); } }
  let doneDownloads = 0, failedDownloads = 0, skipped = 0;
  async function downloadEntry(entry) {
    const finalFile = path.join(OUT_DIR, entry.file);
    if (isImageFile(finalFile)) {
      entry.status = 'done'; entry.bytes = fs.statSync(finalFile).size; entry.error = null;
      manifest.images[entry.index] = entry; skipped++; saveManifest(manifest); return;
    }
    for (let attempt = 1; attempt <= MAX_RETRY; attempt++) {
      try {
        const res = await curlBinary(entry.origUrl, entry.pageUrl, finalFile, ctx);
        entry.status = 'done'; entry.bytes = res.size; entry.contentType = res.contentType; entry.error = null;
        manifest.images[entry.index] = entry; saveManifest(manifest);
        doneDownloads++;
        if (doneDownloads <= 5 || doneDownloads % 10 === 0) log(`DOWNLOAD ok #${entry.index} ${entry.file} ${res.size} bytes (${doneDownloads} done, ${failedDownloads} failed)`);
        return;
      } catch (e) {
        entry.error = e.message;
        log(`DOWNLOAD fail #${entry.index} attempt ${attempt}: ${e.message}`);
        await sleep(3000 * attempt + Math.random() * 1000);
      }
    }
    entry.status = 'failed';
    manifest.images[entry.index] = entry; saveManifest(manifest);
    failedDownloads++;
    log(`DOWNLOAD GIVEUP #${entry.index} ${entry.origUrl}`);
  }
  async function worker() {
    while (true) {
      let entry;
      if (queue.length) entry = queue.shift();
      else if (!crawling) return;
      else entry = await new Promise(r => waiters.push(r));
      if (entry) await downloadEntry(entry);
    }
  }
  const workers = Array.from({ length: CONCURRENCY }, () => worker());

  for (let i = 0; i < targets.length; i++) {
    const pageUrl = targets[i];
    const index = pageNumberFromUrl(pageUrl) || (i + 1);
    const existing = manifest.images[index];
    if (existing && existing.status === 'done' && existing.file && isImageFile(path.join(OUT_DIR, existing.file))) {
      // still count as skipped; no need fetch page
      if ((i + 1) % 25 === 0) log(`PAGE progress ${i + 1}/${targets.length} (cached) queue=${queue.length} done=${doneDownloads} skip=${skipped} fail=${failedDownloads}`);
      continue;
    }
    let parsed = null;
    let lastErr = '';
    if (existing && existing.origUrl && existing.origName) {
      parsed = existing;
    }
    for (let attempt = 1; parsed ? false : attempt <= MAX_RETRY; attempt++) {
      try {
        const r = await curlText(pageUrl, GALLERY_URL, ctx);
        if (r.status === 200) {
          if (/too fast|temporarily banned|excessive/i.test(r.body)) {
            lastErr = 'rate-limit page';
            log(`PAGE #${index} rate-limit detected, sleep 60s`);
            await sleep(60000);
            continue;
          }
          parsed = parseImagePage(r.body);
          if (parsed) break;
          lastErr = 'Download original link not found';
          // dump for debugging
          if (attempt === MAX_RETRY) fs.writeFileSync(path.join(STATE_DIR, `fail_page_${index}.html`), r.body, 'utf8');
        } else {
          lastErr = `HTTP ${r.status}`;
          if (r.status === 429 || r.status === 509) await sleep(30000);
        }
      } catch (e) { lastErr = e.message; }
      log(`PAGE #${index} attempt ${attempt}/${MAX_RETRY} failed: ${lastErr}`);
      await sleep(4000 * attempt);
    }
    if (!parsed) {
      manifest.images[index] = { index, pageUrl, status: 'page_failed', error: lastErr };
      saveManifest(manifest);
      log(`PAGE GIVEUP #${index} ${pageUrl}: ${lastErr}`);
    } else {
      const file = `${String(index).padStart(4, '0')}_${parsed.origName}`;
      const entry = { index, pageUrl, ...parsed, file, status: 'pending', bytes: null, error: null };
      manifest.images[index] = entry;
      saveManifest(manifest);
      // if file already exists valid, mark done inline
      const finalFile = path.join(OUT_DIR, file);
      if (isImageFile(finalFile)) {
        entry.status = 'done'; entry.bytes = fs.statSync(finalFile).size; skipped++; saveManifest(manifest);
      } else {
        queue.push(entry); wake();
      }
    }
    if ((i + 1) % 10 === 0) log(`PAGE progress ${i + 1}/${targets.length} index=${index} queue=${queue.length} done=${doneDownloads} skip=${skipped} fail=${failedDownloads}`);
    // polite delay between image page requests
    await sleep(950 + Math.random() * 350);
  }
  crawling = false;
  wake();
  log(`Crawl finished; waiting for ${queue.length} downloads...`);
  await Promise.all(workers);
  const summary = {
    targets: targets.length, done: doneDownloads, skipped, failed: failedDownloads,
    imagesInManifest: Object.keys(manifest.images).length,
    finishedAt: new Date().toISOString()
  };
  log('FINISHED ' + JSON.stringify(summary));
  saveManifest(manifest);
  try { fs.rmSync(ctx.cookieJar, { force: true }); } catch {}
}
main().catch(e => { log('FATAL ' + (e.stack || e.message)); process.exit(1); });