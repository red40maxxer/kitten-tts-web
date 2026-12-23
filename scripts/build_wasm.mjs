import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = new URL('..', import.meta.url);
const src = new URL('wasm/target/wasm32-unknown-unknown/release/kitten_wasm.wasm', root);
const dist = new URL('dist/', root);
const dst = new URL('kitten_wasm.wasm', dist);

const flags = process.env.RUSTFLAGS ? `${process.env.RUSTFLAGS} -C target-feature=+simd128` : '-C target-feature=+simd128';
execFileSync('cargo', ['build', '--manifest-path', 'wasm/Cargo.toml', '--target', 'wasm32-unknown-unknown', '--release'], {
  cwd: fileURLToPath(root),
  stdio: 'inherit',
  env: { ...process.env, RUSTFLAGS: flags },
});

fs.mkdirSync(dist, { recursive: true });
fs.copyFileSync(src, dst);
console.log(`wrote ${fileURLToPath(dst)} (${fs.statSync(dst).size} bytes)`);
