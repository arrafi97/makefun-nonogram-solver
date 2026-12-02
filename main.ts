// Nonogram solver: exact line DP + loopy belief propagation + greedy decimation
// with culprit-flip restarts.
//
// Original implementation (MIT). The line solver is the standard exact
// forward/backward DP over block placements (same algorithm as the kit's
// reference solver, program/generator/subject/nonogram.mjs). Belief propagation
// passes row/column messages with a cavity (divide-out) correction. The search
// is greedy: repeatedly fix the most-confident cell (proving cells by trial
// whenever the unlikely value contradicts), and on contradiction restart with
// the most recent decision in the conflicting line flipped — learned unit
// nogoods accumulate across restarts. Deterministic: every cutoff is
// work-based (line-solve counts), never the wall clock, so two runs write
// identical bytes.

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

// ---------- greedy BP decimation + culprit-flip restarts ----------
// Find a line whose solveLine fails on the current grid. Returns {isRow, idx, cells} or null.
function findConflictLine(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    if (!solveLine(rowBuf, rows[y], rowOut)) {
      const cells = [];
      for (let x = 0; x < W; x++) cells.push(y * W + x);
      return { isRow: true, idx: y, cells };
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    if (!solveLine(colBuf, cols[x], colOut)) {
      const cells = [];
      for (let y = 0; y < H; y++) cells.push(y * W + x);
      return { isRow: false, idx: x, cells };
    }
  }
  return null;
}

// Greedy loop (lineSolve dirty-only + cached BP + verified decimation), no
// recursion. On contradiction, flip the most recent decision in the
// conflicting line and restart; forced cells accumulate as learned nogoods.
// budgetMax is an absolute work count on the shared work counter.
function solveG(puzzle, work, budgetMax) {
  const { width: W, height: H } = puzzle;
  const RESTARTS = 12, BP_AGE = 5, INIT_SWEEPS = 8, REFRESH_SWEEPS = 3, FLIPS_PER_CONTRA = 1;
  const forced = new Map(); // cell -> value (learned flips)
  const triedFlips = new Set(); // "cell:value" already tried and found bad
  let lastGrid = new Int8Array(W * H);
  let badFlips = 0;
  for (let attempt = 0; attempt < RESTARTS; attempt++) {
    if (work.n > budgetMax) break;
    const grid = new Int8Array(W * H);
    const decCell = new Int32Array(W * H).fill(-1); // decision # that set this cell; -1 = propagation/forced (never flippable)
    for (const [cell, v] of forced) grid[cell] = v;
    let ctx = { belief: null, age: 0, R: null, C: null };
    let decisionNo = 0, decisions = 0;
    let dR = null, dC = null;
    let outcome = 'dead'; // 'solved' | 'contra' | 'dead'
    let contraLine = null;
    let bpNoLine = 0;
    for (;;) {
      const ls = lineSolve(puzzle, grid, budgetMax - work.n, dR, dC);
      work.n += ls.work;
      if (work.n > budgetMax) break;
      if (ls.status === 'contradiction') { outcome = 'contra'; contraLine = findConflictLine(puzzle, grid); break; }
      if (ls.status === 'solved') { outcome = 'solved'; break; }
      if (!ctx.belief || ctx.age > BP_AGE) {
        const bp = runBP(puzzle, grid, work, ctx.belief ? REFRESH_SWEEPS : INIT_SWEEPS, 0.005, ctx.belief ? { R: ctx.R, C: ctx.C } : null);
        if (work.n > budgetMax) break;
        if (!bp.ok) {
          // BP found a line with no valid placement: a contradiction (or a
          // numerical underflow). Learn from it only if a line really fails.
          const cl = findConflictLine(puzzle, grid);
          if (cl) { outcome = 'contra'; contraLine = cl; break; }
          if (++bpNoLine > 2) break; // numerical issue, not a real contradiction
          ctx.age = 0; ctx.belief = null; ctx.R = null; ctx.C = null; // retry fresh next round
          continue;
        }
        bpNoLine = 0;
        ctx.belief = bp.belief; ctx.R = bp.R; ctx.C = bp.C; ctx.age = 0;
      }
      let best = -1, bestConf = -1;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const conf = Math.abs(ctx.belief[i] - 0.5);
        if (conf > bestConf) { bestConf = conf; best = i; }
      }
      if (best < 0) break;
      const likely = ctx.belief[best] >= 0.5 ? FILLED : EMPTY;
      const unlikely = likely === FILLED ? EMPTY : FILLED;
      const br = (best / W) | 0, bc = best % W;
      const trial = grid.slice();
      trial[best] = unlikely;
      const tR = new Uint8Array(H); tR[br] = 1;
      const tC = new Uint8Array(W); tC[bc] = 1;
      const tr = lineSolve(puzzle, trial, budgetMax - work.n, tR, tC);
      work.n += tr.work;
      if (work.n > budgetMax) break;
      if (tr.status === 'contradiction') {
        grid[best] = likely; // proven by the trial given the current partial assignment;
        // it is flippable as a restart constraint: flipping it forces the search
        // to avoid the earlier decisions that implied it.
        decCell[best] = decisionNo++;
        ctx.age++;
        dR = tR; dC = tC;
        continue;
      }
      if (tr.status === 'solved') { grid.set(trial); outcome = 'solved'; break; }
      grid[best] = likely;
      decCell[best] = decisionNo++;
      decisions++;
      ctx.age++;
      dR = tR; dC = tC;
      if (decisions > 5000) break;
    }
    lastGrid = grid;
    if (outcome === 'solved' && verify(puzzle, grid)) return { solution: grid, partial: grid };
    if (work.n > budgetMax) break;
    if (outcome !== 'contra') break; // dead (no contradiction to learn from)
    // Learn: flip the most recent decision cell(s) in the conflicting line.
    const culprits = [];
    if (contraLine) {
      const ds = [];
      for (const cell of contraLine.cells) {
        if (decCell[cell] >= 0) ds.push([decCell[cell], cell]);
      }
      ds.sort((a, b) => b[0] - a[0]);
      for (const [, cell] of ds.slice(0, FLIPS_PER_CONTRA)) culprits.push([cell, grid[cell]]);
    }
    if (culprits.length === 0) {
      // Contradiction not attributable to a decision in this attempt: the
      // forced set itself is likely inconsistent. Drop the most recent flip.
      if (forced.size === 0) break;
      const keys = [...forced.keys()];
      forced.delete(keys[keys.length - 1]);
      if (++badFlips > 4) break;
      continue;
    }
    let learned = 0;
    for (const [cell, val] of culprits) {
      const flipped = val === FILLED ? EMPTY : FILLED;
      const key = cell + ':' + flipped;
      if (triedFlips.has(key) || forced.has(cell)) continue;
      forced.set(cell, flipped);
      triedFlips.add(key);
      learned++;
    }
    if (learned === 0) { if (++badFlips > 4) break; continue; }
  }
  return { solution: null, partial: lastGrid };
}

function solvePuzzle(puzzle, work, budgetMax) {
  return solveG(puzzle, work, budgetMax);
}

// ---------- main: one global work budget, shared across the set ----------
// Each puzzle gets up to its tier cap, but never less than its fair share of
// what is left; a modest reserve (typical cost, not the cap) is held for the
// puzzles still to come, so one expensive puzzle cannot starve a later one
// that needs ~100k while an unsolvable one cannot eat the whole budget.
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const GLOBAL_WORK = 400000;
const work = { n: 0 };
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const side = Math.max(puzzle.width, puzzle.height);
  const tierCap = side <= 25 ? 20000 : side <= 30 ? 20000 : side <= 50 ? 80000 : 120000;
  const reserve = side <= 30 ? 2000 : side <= 50 ? 25000 : 40000;
  return { id, puzzle, tierCap, reserve };
});
for (let k = 0; k < puzzles.length; k++) {
  const { id, puzzle, tierCap } = puzzles[k];
  const remain = GLOBAL_WORK - work.n;
  const fair = Math.floor(remain / (puzzles.length - k));
  let reserveLater = 0;
  for (let j = k + 1; j < puzzles.length; j++) reserveLater += puzzles[j].reserve;
  const cap = Math.max(500, Math.min(tierCap, Math.max(fair, remain - reserveLater)));
  const { solution, partial } = solvePuzzle(puzzle, work, work.n + cap);
  const grid = solution ?? partial;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
