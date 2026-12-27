// Download WD14 EVA02-Large v3 tagger (ONNX + tags csv) from hf-mirror.
// Usage: node scripts/download_wd14.mjs [--concurrency 6]
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT = path.resolve(__dirname, '..');
const OUT_DIR = path.join(PROJECT, 'models', 'wd14');
const LOG = path.join(PROJECT, 'data', '.state', 'wd14_download.log');
const BASE = 'https://hf-mirror.com/SmilingWolf/wd-eva02-large-tagger-v3/resolve/main';
const args = process.argv.slice(2);
function arg(name, def) { const i = args.indexOf(name); return i === -1 ? def : (args[i + 1] ?? def); }
const CONCURRENCY = Math.max(1, Number(arg('--concurrency', '6')));
const CHUNK = 24 * 1024 * 1024;
const FILES = [
  { rel: 'model.onnx', name: 'model.onnx', size: 1260435999, sha256: '9e768793060c7939b277ccb382783e8670e8a042d29d77aa736be0c8cc898bfc' },
  { rel: 'selected_tags.csv', name: 'selected_tags.csv', size: 308468, sha256: null },
];
fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(path.dirname(LOG), { recursive: true });
function log(...a) { const s = `[${new Date().toISOString()}] ${a.join(' ')}`; console.log(s); try { fs.appendFileSync(LOG, s + '\n'); } catch {} }
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function fetchChunk(url, start, end, timeout = 240000) {
  const cArgs = ['-sS', '--http1.1', '-L', '--fail', '--max-time', String(Math.round(timeout / 1000)), '-r', `${start}-${end}`, url];
  const { stdout } = await execFileAsync('curl.exe', cArgs, { encoding: 'buffer', maxBuffer: 64 * 1024 * 1024, timeout: timeout + 10000 });
  const want = end - start + 1;
  if (!stdout || stdout.length !== want) throw new Error(`bad chunk length ${stdout ? stdout.length : 0} != ${want}`);
  return stdout;
}
async function sha256File(file) {
  return await new Promise((resolve, reject) => {
    const h = crypto.createHash('sha256');
    const s = fs.createReadStream(file);
    s.on('data', d => h.update(d));
    s.on('end', () => resolve(h.digest('hex')));
    s.on('error', reject);
  });
}
async function downloadFile(f) {
  const finalFile = path.join(OUT_DIR, f.name);
  if (fs.existsSync(finalFile) && fs.statSync(finalFile).size === f.size) {
    const h = f.sha256 ? await sha256File(finalFile) : '';
    if (!f.sha256 || h === f.sha256) { log(`SKIP exists ${finalFile}`); return; }
  }
  const part = finalFile + '.part';
  fs.rmSync(part, { force: true });
  const fd = fs.openSync(part, 'w');
  fs.ftruncateSync(fd, f.size);
  const url = `${BASE}/${f.rel}`;
  const totalChunks = Math.ceil(f.size / CHUNK);
  let next = 0, completed = 0, bytesDone = 0;
  const startAt = Date.now();
  log(`START ${f.name} size=${f.size} chunks=${totalChunks} concurrency=${CONCURRENCY}`);
  const progressTimer = setInterval(() => {
    const mbps = bytesDone / 1048576 / Math.max(1, (Date.now() - startAt) / 1000);
    log(`PROGRESS ${f.name} ${completed}/${totalChunks} chunks ${(bytesDone / 1048576).toFixed(1)}/${(f.size / 1048576).toFixed(1)} MB avg=${mbps.toFixed(2)} MB/s`);
  }, 20000);
  async function worker() {
    while (true) {
      const i = next++;
      if (i >= totalChunks) return;
      const start = i * CHUNK;
      const end = Math.min(f.size - 1, start + CHUNK - 1);
      let buf = null, lastErr = '';
      for (let attempt = 1; attempt <= 8; attempt++) {
        try { buf = await fetchChunk(url, start, end); break; } catch (e) {
          lastErr = e.message;
          log(`CHUNK ${f.name} ${i} attempt ${attempt} fail: ${lastErr}`);
          await sleep(2000 * attempt + Math.random() * 1000);
        }
      }
      if (!buf) { clearInterval(progressTimer); throw new Error(`chunk ${i} failed: ${lastErr}`); }
      fs.writeSync(fd, buf, 0, buf.length, start);
      completed++; bytesDone += buf.length;
    }
  }
  try {
    await Promise.all(Array.from({ length: CONCURRENCY }, () => worker()));
  } finally {
    clearInterval(progressTimer);
    try { fs.closeSync(fd); } catch {}
  }
  const st = fs.statSync(part);
  if (st.size !== f.size) throw new Error(`size mismatch ${st.size} != ${f.size}`);
  if (f.sha256) {
    const h = await sha256File(part);
    if (h !== f.sha256) throw new Error(`sha256 mismatch ${h} != ${f.sha256}`);
  }
  fs.rmSync(finalFile, { force: true });
  fs.renameSync(part, finalFile);
  log(`DONE ${finalFile} ${f.size} bytes`);
}
for (const f of FILES) await downloadFile(f);
log('ALL DONE');