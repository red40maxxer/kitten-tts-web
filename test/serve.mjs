// Static server for the demo and browser test. /hf/<repo>/resolve/main/<file> serves Hugging Face files
// through test/.cache (pass ?hub=http://localhost:<port>/hf to the page to use it).
// usage: node test/serve.mjs [port]
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { hfFile } from './local.mjs';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const HF = /^\/hf\/KittenML\/([^/]+)\/resolve\/main\/(.+)$/;

export function serve(port = 0) {
  const server = http.createServer(async (req, res) => {
    try {
      const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
      const m = HF.exec(url);
      const file = m ? await hfFile(m[1], m[2]) : path.join(ROOT, url === '/' ? 'index.html' : url);
      if (!file.startsWith(ROOT) && !m) throw new Error('outside root');
      const body = fs.readFileSync(file);
      res.writeHead(200, { 'content-type': TYPES[path.extname(file)] ?? 'application/octet-stream', 'content-length': body.length });
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  return new Promise((resolve) => server.listen(port, '127.0.0.1', () => resolve(server)));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const server = await serve(Number(process.argv[2] ?? 8080));
  console.log(`http://127.0.0.1:${server.address().port}/`);
}
