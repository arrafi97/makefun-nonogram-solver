// Nonogram solver: exact line DP + loopy belief propagation + verified decimation DFS.
//
// Original implementation (MIT). The line solver is the standard exact
// forward/backward DP over block placements (same algorithm as the kit's
// reference solver, program/generator/subject/nonogram.mjs). Belief propagation
// passes row/column messages with a cavity (divide-out) correction; the search
// branches on the most-confident cell, proving cells by trial whenever the
// unlikely value contradicts. Deterministic: every cutoff is work-based
// (line-solve counts), never the wall clock, so two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---------- puzzle ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}
function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const lc = (cells) => { const o = []; let r = 0; for (const c of cells) { if (c === FILLED) r++; else if (r > 0) { o.push(r); r = 0; } } if (r > 0) o.push(r); return o; };
  for (let y = 0; y < H; y++) if (!same(lc(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(lc(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  return true;
}

// ---------- exact boolean line solver ----------
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const empB = new Int32Array(L + 1), filB = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) { empB[i + 1] = empB[i] + (line[i] === EMPTY ? 1 : 0); filB[i + 1] = filB[i] + (line[i] === FILLED ? 1 : 0); }
  const noEmpty = (a, b) => empB[b] - empB[a] === 0;
  const noFilled = (a, b) => filB[b] - filB[a] === 0;
  const W1 = L + 1, fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2, bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L), fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point (dirty flags). Returns {status, work}.
function lineSolve(puzzle, grid, budget, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// ---------- weighted line DP (belief propagation) ----------
const SC = { L: 0, k: 0, wf: null, we: null, pwe: null, swe: null, pwf: null, zc: null, fwd: null, bwd: null, diff: null, marg: null };
function scratch(L, k) {
  if (SC.L < L || SC.k < k) {
    const nL = Math.max(L, SC.L), nk = Math.max(k, SC.k);
    SC.wf = new Float64Array(nL); SC.we = new Float64Array(nL);
    SC.pwe = new Float64Array(nL + 1); SC.swe = new Float64Array(nL + 1);
    SC.pwf = new Float64Array(nL + 1); SC.zc = new Int32Array(nL + 1);
    SC.fwd = new Float64Array((nk + 1) * (nL + 1));
    SC.bwd = new Float64Array((nk + 1) * (nL + 2));
    SC.diff = new Float64Array(nL + 1); SC.marg = new Float64Array(nL);
    SC.L = nL; SC.k = nk;
  }
  return SC;
}
function lineWeighted(line, clue, w) {
  const L = line.length, k = clue.length;
  const { wf, we, pwe, swe, pwf, zc, fwd, bwd, diff, marg } = scratch(L, k);
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) { wf[i] = 1; we[i] = 0; }
    else if (line[i] === EMPTY) { wf[i] = 0; we[i] = 1; }
    else { const p = w[i] < 1e-4 ? 1e-4 : w[i] > 0.9999 ? 0.9999 : w[i]; wf[i] = p; we[i] = 1 - p; }
  }
  pwe[0] = 1; swe[L] = 1; pwf[0] = 1; zc[0] = 0;
  for (let i = 0; i < L; i++) { pwe[i + 1] = pwe[i] * we[i]; pwf[i + 1] = pwf[i] * (wf[i] === 0 ? 1 : wf[i]); zc[i + 1] = zc[i] + (wf[i] === 0 ? 1 : 0); }
  for (let i = L - 1; i >= 0; i--) swe[i] = swe[i + 1] * we[i];
  const blockW = (s, e) => (zc[e] - zc[s] > 0 ? 0 : pwf[e] / pwf[s]);
  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = pwe[i];
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W + i - 1] * we[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bw = blockW(s, i);
        if (bw > 0) {
          if (j === 1) v += fwd[s] * bw;
          else if (s >= 1) v += fwd[(j - 1) * W + s - 1] * we[s - 1] * bw;
        }
      }
      fwd[j * W + i] = v;
    }
  }
  const total = fwd[k * W + L];
  if (!(total > 0)) return { ok: false, total: 0 };
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = swe[i];
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j * W2 + i + 1] * we[i];
      const e = i + len;
      if (e <= L) {
        const bw = blockW(i, e);
        if (bw > 0) {
          if (j === k - 1) v += bwd[k * W2 + e] * bw;
          else if (e < L) v += bwd[(j + 1) * W2 + e + 1] * we[e] * bw;
        }
      }
      bwd[j * W2 + i] = v;
    }
  }
  for (let c = 0; c <= L; c++) diff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      const bw = blockW(s, e);
      if (bw === 0) continue;
      let left, right;
      if (j === 0) left = pwe[s];
      else if (s < 1) continue;
      else left = fwd[j * W + s - 1] * we[s - 1];
      if (j === k - 1) right = bwd[k * W2 + e];
      else if (e >= L) continue;
      else right = bwd[(j + 1) * W2 + e + 1] * we[e];
      const wgt = left * right * bw;
      if (wgt > 0) { diff[s] += wgt; diff[e] -= wgt; }
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) { run += diff[c]; marg[c] = run / total; }
  return { ok: true, total, marg: marg.slice(0, L) };
}

// ---------- loopy belief propagation ----------
const clampP = (p) => (p < 1e-4 ? 1e-4 : p > 0.9999 ? 0.9999 : p);
const logit = (p) => Math.log(clampP(p) / (1 - clampP(p)));
const sigmoid = (z) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
function runBP(puzzle, grid, work, maxSweeps, eps, warm) {
  const { width: W, height: H, rows, cols } = puzzle;
  const R = new Float64Array(W * H), C = new Float64Array(W * H);
  if (warm && warm.R && warm.C) { R.set(warm.R); C.set(warm.C); }
  else {
    for (let y = 0; y < H; y++) {
      const d = rows[y].reduce((a, b) => a + b, 0) / W;
      for (let x = 0; x < W; x++) R[y * W + x] = d;
    }
    for (let x = 0; x < W; x++) {
      const d = cols[x].reduce((a, b) => a + b, 0) / H;
      for (let y = 0; y < H; y++) C[y * W + x] = d;
    }
  }
  const rowBuf = new Int8Array(W), colBuf = new Int8Array(H);
  const wRow = new Float64Array(W), wCol = new Float64Array(H);
  let sweeps = 0, maxChange = 1;
  for (; sweeps < maxSweeps && maxChange > eps; sweeps++) {
    maxChange = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; wRow[x] = C[y * W + x]; }
      work.n++;
      const r = lineWeighted(rowBuf, rows[y], wRow);
      if (!r.ok) return { ok: false, belief: null, sweeps, work: work.n };
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const msg = sigmoid(logit(r.marg[x]) - logit(C[i]));
        const nv = sigmoid(0.5 * logit(R[i]) + 0.5 * logit(msg));
        const d = Math.abs(nv - R[i]);
        if (d > maxChange) maxChange = d;
        R[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; wCol[y] = R[y * W + x]; }
      work.n++;
      const r = lineWeighted(colBuf, cols[x], wCol);
      if (!r.ok) return { ok: false, belief: null, sweeps, work: work.n };
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const msg = sigmoid(logit(r.marg[y]) - logit(R[i]));
        const nv = sigmoid(0.5 * logit(C[i]) + 0.5 * logit(msg));
        const d = Math.abs(nv - C[i]);
        if (d > maxChange) maxChange = d;
        C[i] = nv;
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === FILLED) belief[i] = 1;
    else if (grid[i] === EMPTY) belief[i] = 0;
    else belief[i] = sigmoid(logit(R[i]) + logit(C[i]));
  }
  return { ok: true, belief, R, C, sweeps, work: work.n };
}

// ---------- BP-guided DFS with verified decimation ----------
function dfsBP(puzzle, grid, work, budget, ctx, dirtyR, dirtyC) {
  const { width: W, height: H } = puzzle;
  let dR = dirtyR, dC = dirtyC;
  for (;;) {
    const ls = lineSolve(puzzle, grid, budget.max - work.n, dR, dC);
    work.n += ls.work;
    if (work.n > budget.max) return null;
    if (ls.status === 'contradiction') return null;
    if (ls.status === 'solved') return grid;
    if (!ctx.belief || ctx.age > 50) {
      const bp = runBP(puzzle, grid, work, ctx.belief ? 3 : 8, 0.005, ctx.belief ? { R: ctx.R, C: ctx.C } : null);
      if (!bp.ok || work.n > budget.max) return null;
      ctx.belief = bp.belief; ctx.R = bp.R; ctx.C = bp.C; ctx.age = 0;
    }
    let best = -1, bestConf = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const conf = Math.abs(ctx.belief[i] - 0.5);
      if (conf > bestConf) { bestConf = conf; best = i; }
    }
    if (best < 0) return null;
    const likely = ctx.belief[best] >= 0.5 ? FILLED : EMPTY;
    const unlikely = likely === FILLED ? EMPTY : FILLED;
    const br = (best / W) | 0, bc = best % W;
    const trial = grid.slice();
    trial[best] = unlikely;
    const tR = new Uint8Array(H); tR[br] = 1;
    const tC = new Uint8Array(W); tC[bc] = 1;
    const tr = lineSolve(puzzle, trial, budget.max - work.n, tR, tC);
    work.n += tr.work;
    if (work.n > budget.max) return null;
    if (tr.status === 'contradiction') {
      grid[best] = likely;
      ctx.age++;
      dR = tR; dC = tC;
      continue;
    }
    if (tr.status === 'solved') return trial;
    for (const v of [likely, unlikely]) {
      const g = grid.slice();
      g[best] = v;
      const childCtx = { belief: ctx.belief, age: ctx.age + 1, R: ctx.R, C: ctx.C };
      const cR = new Uint8Array(H); cR[br] = 1;
      const cC = new Uint8Array(W); cC[bc] = 1;
      const r = dfsBP(puzzle, g, work, budget, childCtx, cR, cC);
      if (r) return r;
      if (work.n > budget.max) return null;
    }
    return null;
  }
}

function solvePuzzle(puzzle, work, budgetMax) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const sol = dfsBP(puzzle, grid, work, { max: budgetMax }, { belief: null, age: 0, R: null, C: null }, null, null);
  return { solution: sol, partial: grid };
}

// ---------- main: one global work budget, fair-shared across the set ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const GLOBAL_WORK = 350000;
const work = { n: 0 };
const ids = readdirSync(I).sort();
for (let k = 0; k < ids.length; k++) {
  const id = ids[k];
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const side = Math.max(puzzle.width, puzzle.height);
  const tierCap = side <= 25 ? 20000 : side <= 30 ? 20000 : side <= 50 ? 80000 : 120000;
  const remain = GLOBAL_WORK - work.n;
  const fair = Math.floor(remain / (ids.length - k));
  const cap = Math.max(500, Math.min(tierCap, fair));
  const { solution, partial } = solvePuzzle(puzzle, work, work.n + cap);
  const grid = solution ?? partial;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
