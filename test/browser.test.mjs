// Headless Chrome: load each model through the Web Worker API and measure time to first audio, real-time factor and
// peak renderer memory (Windows commit charge, the OS's private bytes) with the CPU throttled.
// usage: node test/browser.test.mjs [--rate 4] [--main] [--ort] [--chrome path] [--hub hf|local] [model:weights ...]
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { serve } from './serve.mjs';

const args = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = args.indexOf(`--${name}`);
  return i < 0 ? dflt : args.splice(i, 2)[1];
};
function findChrome() {
  if (process.env.CHROME_PATH && fs.existsSync(process.env.CHROME_PATH)) return process.env.CHROME_PATH;
  const candidates = process.platform === 'win32'
    ? ['C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe']
    : process.platform === 'darwin'
      ? ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/Applications/Chromium.app/Contents/MacOS/Chromium']
      : ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser'];
  const hit = candidates.find((p) => fs.existsSync(p));
  if (!hit) throw new Error('Chrome/Chromium not found; pass --chrome <path> or set CHROME_PATH');
  return hit;
}

const rate = Number(opt('rate', 4));
const chrome = opt('chrome', null) ?? findChrome();
const hubMode = opt('hub', 'local');
// Chrome cannot CPU-throttle workers, so --main runs the same engine on the (throttled) page thread instead
const main = args.includes('--main') && args.splice(args.indexOf('--main'), 1).length > 0;
const useOrt = args.includes('--ort') && args.splice(args.indexOf('--ort'), 1).length > 0;
const runtime = useOrt ? 'ort' : 'wasm';
const configs = args.length ? args : ['pico:int4', 'pico:int8', 'nano:int4', 'nano:int8'];

const SHORT = 'Hello.';
const TWELVE = 'Could you please call the nurse, I think my IV is leaking?';
const LONG = 'I woke up this morning feeling a little better than yesterday, though my back still aches. The nurse said '
  + 'the swelling has gone down, and the doctor wants to try walking this afternoon. If everything goes well, I might '
  + 'be able to go home by Friday. Please let my sister know, and ask her to bring my blue sweater.';

function peakCommitMB(pid) {
  if (process.platform !== 'win32') return NaN;
  const out = execFileSync('powershell', ['-NoProfile', '-Command',
    `(Get-Process -Id ${pid}).PeakPagedMemorySize64`], { encoding: 'utf8' });
  return Number(out.trim()) / 2 ** 20;
}

async function rendererPid(browser) {
  const s = await browser.target().createCDPSession();
  const { processInfo } = await s.send('SystemInfo.getProcessInfo');
  await s.detach();
  return processInfo.filter((p) => p.type === 'renderer').sort((a, b) => b.cpuTime - a.cpuTime)[0]?.id;
}

const server = await serve();
const base = `http://127.0.0.1:${server.address().port}`;
const results = [];
for (const cfg of configs) {
  const [model, weights] = cfg.split(':');
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'kitten-'));
  const browser = await puppeteer.launch({ executablePath: chrome, headless: true, userDataDir: profile, args: ['--no-first-run'] });
  try {
    const page = await browser.newPage();
    page.on('console', (m) => m.type() === 'error' && console.error('[page]', m.text()));
    await page.goto(`${base}/test/bench.html`);
    await (await page.createCDPSession()).send('Emulation.setCPUThrottlingRate', { rate });
    const pid = await rendererPid(browser);
    const baseline = peakCommitMB(pid);
    page.on('requestfailed', (q) => console.error('[failed]', q.url()));
    page.on('response', (q) => q.status() >= 400 && console.error('[http]', q.status(), q.url()));
    const loadMs = await page.evaluate(async (o) => {
      const ortUrl = '/node_modules/onnxruntime-web/dist/ort.wasm.min.mjs';
      const opts = { model: o.model, weights: o.weights };
      if (o.hub) opts.hub = o.hub;
      const t = performance.now();
      if (o.main) {
        const { KittenEngine } = await import('/dist/engine.js');
        if (o.useOrt) {
          const ort = await import(ortUrl);
          ort.env.wasm.numThreads = 1;
          ort.env.wasm.wasmPaths = new URL('./', new URL(ortUrl, location.href)).href;
          window.tts = await KittenEngine.load(ort, { ...opts, sessionOptions: { executionProviders: ['wasm'], enableCpuMemArena: false } });
        } else {
          const { createWasmOrt } = await import('/dist/wasm-ort.js');
          const ort = await createWasmOrt();
          window.tts = await KittenEngine.load(ort, opts);
        }
      } else {
        const { KittenTTS } = await import('/dist/index.js');
        window.tts = await KittenTTS.load(o.useOrt ? { ...opts, ortUrl } : opts);
      }
      window.run = async (text, split = 'sentence') => {
        const t0 = performance.now();
        let first = 0, samples = 0, chunks = 0;
        for await (const c of window.tts.stream(text, { split })) {
          first ||= performance.now() - t0;
          samples += c.audio.length;
          chunks++;
        }
        const ms = performance.now() - t0, audioS = samples / window.tts.sampleRate;
        return { first, ms, audioS, rtf: ms / 1000 / audioS, chunks };
      };
      window.med = async (text, n, split) => {
        const runs = [];
        for (let i = 0; i < n; i++) runs.push(await window.run(text, split));
        runs.sort((a, b) => a.ms - b.ms);
        return runs[n >> 1];
      };
      return performance.now() - t;
    }, { model, weights, main, useOrt, hub: hubMode === 'local' ? `${base}/hf` : null });
    const afterLoad = peakCommitMB(pid);
    const r = await page.evaluate(async (o) => {
      await window.run('Warm up.');
      return { short: await window.med(o.SHORT, 5), twelve: await window.med(o.TWELVE, 5) };
    }, { SHORT, TWELVE });
    const afterShort = peakCommitMB(pid);
    r.long = await page.evaluate((text) => window.med(text, 3), LONG);
    const afterSentences = peakCommitMB(pid);
    r.longModel = await page.evaluate((text) => window.med(text, 3, 'model'), LONG);
    r.afterSentencesMB = afterSentences;
    r.loadMs = loadMs;
    r.afterLoadMB = afterLoad;
    r.afterShortMB = afterShort;
    const peak = peakCommitMB(pid);
    results.push({ cfg, rate, thread: main ? 'main' : 'worker', runtime, ...r, baselineMB: baseline, peakMB: peak });
    const f = (x) => `${x.first.toFixed(0)} ms first / ${x.ms.toFixed(0)} ms total, ${x.audioS.toFixed(2)} s audio, RTF ${x.rtf.toFixed(3)}`;
    console.log(`${cfg} @${rate}x ${main ? 'main thread' : 'worker'} (${runtime})  load ${(r.loadMs / 1000).toFixed(1)} s | short: ${f(r.short)} | 12 words: ${f(r.twelve)} | `
      + `paragraph, ${r.long.chunks} sentences: ${f(r.long)} | paragraph, split 'model' (${r.longModel.chunks} chunk): ${f(r.longModel)}\n`
      + `  renderer peak commit MB: blank page ${baseline.toFixed(0)}, loaded ${r.afterLoadMB.toFixed(0)}, after short+12 words ${r.afterShortMB.toFixed(0)}, `
      + `after paragraph by sentence ${r.afterSentencesMB.toFixed(0)}, after paragraph in one chunk ${peak.toFixed(0)}`);
  } finally {
    await browser.close();
    fs.rmSync(profile, { recursive: true, force: true });
  }
}
server.close();
fs.mkdirSync(new URL('./out/', import.meta.url), { recursive: true });
fs.writeFileSync(new URL(`./out/browser-${rate}x-${main ? 'main' : 'worker'}-${runtime}.json`, import.meta.url), JSON.stringify(results, null, 1));
