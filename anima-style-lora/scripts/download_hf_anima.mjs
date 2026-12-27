// Resilient parallel range downloader for Anima files from hf-mirror (direct; local proxy fallback).
// Resumes existing .part files by detecting already-written non-zero chunks; splits stubborn chunks recursively.
// Usage: node scripts/download_hf_anima.mjs [--concurrency 8] [--only vae|te|base|wai]
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT = path.resolve(__dirname, '..');
const MODELS = path.join(PROJECT, 'models');
const LOG = path.join(PROJECT, 'data', '.state', 'models_download.log');
const BASE = 'https://hf-mirror.com/circlestone-labs/Anima/resolve/main/split_files';
const PROXY = 'http://127.0.0.1:10809';
const args = process.argv.slice(2);
function arg(name, def) { const i = args.indexOf(name); return i === -1 ? def : (args[i + 1] ?? def); }
const CONCURRENCY = Math.max(1, Number(arg('--concurrency', '8')));
const ONLY = arg('--only', '');
const CHUNK = 24 * 1024 * 1024;
const FILES = [
  { key: 'vae', rel: 'vae/qwen_image_vae.safetensors', dir: 'vae', name: 'qwen_image_vae.safetensors', size: 253806246, sha256: 'a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f' },
  { key: 'te', rel: 'text_encoders/qwen_3_06b_base.safetensors', dir: 'text_encoders', name: 'qwen_3_06b_base.safetensors', size: 1192135096, sha256: 'cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba' },
  { key: 'base', rel: 'diffusion_models/anima-base-v1.0.safetensors', dir: 'diffusion_models', name: 'anima-base-v1.0.safetensors', size: 4182218328, sha256: 'bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e' },
  // WAI-ANIMA v1.0 (Civitai model 2544636 / version 2983680). SHA256 matches Civitai API; mirrored on HF as LarryAIDraw/WAI-ANIMA1.
  { key: 'wai', base: 'https://hf-mirror.com/LarryAIDraw/WAI-ANIMA1/resolve/main', rel: 'WAI-ANIMA1.safetensors', dir: 'diffusion_models', name: 'WAI-ANIMA1.safetensors', size: 4182233976, sha256: '9d5a1e1393c2978d6a979fab38fb0dee00bc2a94e354196c9f3cf2f6f56d5fbf' },
].filter(f => !ONLY || f.key === ONLY);

fs.mkdirSync(path.dirname(LOG), { recursive: true });
function log(...a) { const s = `[${new Date().toISOString()}] ${a.join(' ')}`; console.log(s); try { fs.appendFileSync(LOG, s + '\n'); } catch {} }
const sleep = ms => new Promise(r => setTimeout(r, ms));
function brief(e) { return String(e && e.message ? e.message : e).replace(/\s+/g, ' ').slice(0, 180); }

async function curlRange(url, start, end, timeout, viaProxy) {
  const cArgs = ['-sS', '--http1.1', '-L', '--fail', '--max-time', String(Math.round(timeout / 1000))];
  if (viaProxy) cArgs.push('-x', PROXY);
  cArgs.push('-r', `${start}-${end}`, url);
  const { stdout } = await execFileAsync('curl.exe', cArgs, { encoding: 'buffer', maxBuffer: 64 * 1024 * 1024, timeout: timeout + 10000 });
  const want = end - start + 1;
  if (!stdout || stdout.length !== want) throw new Error(`bad chunk length ${stdout ? stdout.length : 0} != ${want}`);
  return stdout;
}

const PIECE = 4 * 1024 * 1024;
async function fetchChunk(url, start, end, label) {
  const len = end - start + 1;
  if (len <= 0) return Buffer.alloc(0);
  // hf-mirror's schannel connection is unreliable on >~4MB responses after the first GBs;
  // split into 4MB pieces, and retry direct -> local proxy for each piece.
  if (len > PIECE) {
    const parts = [];
    let pos = start;
    let idx = 0;
    const total = Math.ceil(len / PIECE);
    while (pos <= end) {
      const pieceEnd = Math.min(end, pos + PIECE - 1);
      idx++;
      parts.push(await fetchChunk(url, pos, pieceEnd, `${label}.p${idx}/${total}`));
      pos = pieceEnd + 1;
    }
    return Buffer.concat(parts);
  }
  // direct attempts on small piece
  for (let a = 1; a <= 4; a++) {
    try { return await curlRange(url, start, end, 90000, false); }
    catch (e) {
      log(`RETRY ${label} direct ${a}/4 bytes=${len}: ${brief(e)}`);
      await sleep(1000 * a);
    }
  }
  // local proxy fallback (stable)
  for (let a = 1; a <= 2; a++) {
    try { return await curlRange(url, start, end, 180000, true); }
    catch (e) {
      log(`RETRY ${label} proxy ${a}/2 bytes=${len}: ${brief(e)}`);
      await sleep(1500);
    }
  }
  throw new Error(`piece ${start}-${end} failed after direct+proxy attempts`);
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

// Detect chunks already completely written by a previous run (preallocated .part has zeros for missing chunks).
function scanWrittenChunks(fd, size, chunkSize) {
  const done = new Set();
  const totalChunks = Math.ceil(size / chunkSize);
  const blockSize = 4 * 1024 * 1024;
  const zero = Buffer.alloc(blockSize);
  const buf = Buffer.allocUnsafe(blockSize);
  for (let i = 0; i < totalChunks; i++) {
    const start = i * chunkSize;
    const end = Math.min(size, start + chunkSize);
    let nonZero = false;
    for (let pos = start; pos < end; pos += blockSize) {
      const want = Math.min(blockSize, end - pos);
      const n = fs.readSync(fd, buf, 0, want, pos);
      if (n <= 0) break;
      if (!buf.subarray(0, n).equals(zero.subarray(0, n))) { nonZero = true; break; }
    }
    if (nonZero) done.add(i);
  }
  return done;
}

async function downloadFile(f) {
  const outDir = path.join(MODELS, f.dir);
  fs.mkdirSync(outDir, { recursive: true });
  const finalFile = path.join(outDir, f.name);
  if (fs.existsSync(finalFile) && fs.statSync(finalFile).size === f.size) {
    log(`SKIP exists ${finalFile} (${f.size} bytes) — verifying sha256...`);
    const h = await sha256File(finalFile);
    if (h === f.sha256) { log(`VERIFY ok ${finalFile}`); return; }
    log(`WARN hash mismatch ${finalFile}: ${h} != ${f.sha256}; redownload`);
    fs.rmSync(finalFile, { force: true });
  }
  const part = finalFile + '.part';
  const url = `${f.base || BASE}/${f.rel}`;
  const totalChunks = Math.ceil(f.size / CHUNK);
  let fd, doneSet = new Set();
  if (fs.existsSync(part) && fs.statSync(part).size === f.size) {
    fd = fs.openSync(part, 'r+');
    doneSet = scanWrittenChunks(fd, f.size, CHUNK);
    log(`RESUME ${f.name} ${doneSet.size}/${totalChunks} chunks already present in ${part}`);
  } else {
    fs.rmSync(part, { force: true });
    fd = fs.openSync(part, 'w');
    fs.ftruncateSync(fd, f.size);
    log(`FRESH ${f.name} size=${f.size} chunks=${totalChunks}`);
  }
  const missing = [];
  let bytesDone = 0;
  for (let i = 0; i < totalChunks; i++) {
    const start = i * CHUNK;
    const len = Math.min(f.size, start + CHUNK) - start;
    if (doneSet.has(i)) bytesDone += len; else missing.push(i);
  }
  log(`START ${f.name} size=${f.size} chunks=${totalChunks} missing=${missing.length} concurrency=${CONCURRENCY}`);
  let next = 0, completed = doneSet.size;
  const startAt = Date.now();
  const progressTimer = setInterval(() => {
    const mbps = bytesDone / 1048576 / Math.max(1, (Date.now() - startAt) / 1000);
    log(`PROGRESS ${f.name} ${completed}/${totalChunks} chunks ${(bytesDone / 1048576).toFixed(1)}/${(f.size / 1048576).toFixed(1)} MB this-run-avg=${mbps.toFixed(2)} MB/s`);
  }, 20000);
  async function worker() {
    while (true) {
      const qi = next++;
      if (qi >= missing.length) return;
      const i = missing[qi];
      const start = i * CHUNK;
      const end = Math.min(f.size - 1, start + CHUNK - 1);
      const buf = await fetchChunk(url, start, end, `${f.name}#${i}`);
      if (buf.length !== end - start + 1) throw new Error(`chunk ${i} length mismatch after fetch`);
      fs.writeSync(fd, buf, 0, buf.length, start);
      completed++; bytesDone += buf.length;
      log(`CHUNK_OK ${f.name} ${i} (${completed}/${totalChunks})`);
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
  const h = await sha256File(part);
  if (h !== f.sha256) throw new Error(`sha256 mismatch ${h} != ${f.sha256}`);
  fs.rmSync(finalFile, { force: true });
  fs.renameSync(part, finalFile);
  log(`DONE ${finalFile} ${f.size} bytes sha256=${h}`);
}

for (const f of FILES) await downloadFile(f);
log('ALL DONE');