// fetch() for Node tests: file:// URLs from disk, Hugging Face files through a download cache in test/.cache.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const CACHE = fileURLToPath(new URL('./.cache/', import.meta.url));
const HF = /^https:\/\/huggingface\.co\/KittenML\/([^/]+)\/resolve\/main\/(.+)$/;

export async function hfFile(repo, file) {
  const dst = path.join(CACHE, repo, file);
  if (!fs.existsSync(dst)) {
    const res = await fetch(`https://huggingface.co/KittenML/${repo}/resolve/main/${file}`);
    if (!res.ok) throw new Error(`${repo}/${file}: HTTP ${res.status}`);
    fs.mkdirSync(path.dirname(dst), { recursive: true });
    fs.writeFileSync(dst, new Uint8Array(await res.arrayBuffer()));
  }
  return dst;
}

export async function localFetch(url) {
  if (url.startsWith('file:')) return new Response(fs.readFileSync(fileURLToPath(url)));
  const m = HF.exec(url);
  if (m) return new Response(fs.readFileSync(await hfFile(m[1], m[2])));
  return fetch(url);
}

export const readJson = async (repo, file) => JSON.parse(fs.readFileSync(await hfFile(repo, file), 'utf8'));
