import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, Compass, Cpu, ShieldCheck } from 'lucide-react';
import {
  EHR_SETS,
  GENERAL_SETS,
  coverageOf,
  derived,
  fmt,
  frontier2d,
  links,
  metric,
  models,
  pct,
  sizeOk,
  type Model,
} from '../lib/data';
import { C, seriesColor } from '../lib/colors';
import { Pills, SectionHeader, TierBadge } from './ui';

type Size = 'all' | 'le10' | 'le4';
export type ParetoMode = 'macro' | 'general' | 'tradeoff';

const W = 760;
const H = 480;
const M = { t: 28, r: 36, b: 60, l: 64 };
const IW = W - M.l - M.r;
const IH = H - M.t - M.b;

/** [zero-shot base, trained Osler model]. */
const ARROWS: [string, string][] = [
  ['d3-flash', 'Osler-9B'],
  ['pplx-flash', 'Osler-4B'],
];
const HEROES = new Set(['Osler-9B', 'Osler-4B', 'pplx-27B']);

// Glyph metrics for the SVG label fonts (JetBrains Mono ≈ 0.6em advance).
const NAME_CW = 6.65;
const SUB_CW = 6.0;
const BADGE_CW = 6.0;

function bubble(p: number) {
  return 5 + Math.sqrt(p) * 2.1;
}

function colorFor(m: Model) {
  if (m.id === 'Osler-9B') return C.o9;
  if (m.id === 'Osler-4B') return C.o4;
  if (m.id === 'pplx-27B') return C.p27;
  return seriesColor(m.id) === C.other ? C.other : C.base;
}

/** Frontier where X is lower-is-better (size/cost) and Y is higher-is-better (accuracy). */
function frontierEfficiency(pts: { m: Model; xVal: number; yVal: number; full: boolean }[]): Set<string> {
  const fullPts = pts.filter((p) => p.full);
  const out = new Set<string>();
  for (const a of fullPts) {
    const dominated = fullPts.some(
      (b) => b.m.id !== a.m.id && b.xVal <= a.xVal && b.yVal >= a.yVal && (b.xVal < a.xVal || b.yVal > a.yVal),
    );
    if (!dominated) out.add(a.m.id);
  }
  return out;
}

// ------------------------------------------------------------------ geometry
type Pt = [number, number];
export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}
interface Seg {
  a: Pt;
  b: Pt;
  kind: 'frontier' | 'plateau' | 'arrow' | 'leader';
  owner?: string;
}

/** Liang–Barsky: does segment a→b intersect the axis-aligned box? */
function segHitsBox(a: Pt, b: Pt, bx: Box): boolean {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const p = [-dx, dx, -dy, dy];
  const q = [a[0] - bx.x0, bx.x1 - a[0], a[1] - bx.y0, bx.y1 - a[1]];
  let t0 = 0;
  let t1 = 1;
  for (let i = 0; i < 4; i++) {
    if (p[i] === 0) {
      if (q[i] < 0) return false;
    } else {
      const r = q[i] / p[i];
      if (p[i] < 0) {
        if (r > t1) return false;
        if (r > t0) t0 = r;
      } else {
        if (r < t0) return false;
        if (r < t1) t1 = r;
      }
    }
  }
  return true;
}
const boxHit = (a: Box, b: Box) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
const inflate = (b: Box, d: number): Box => ({ x0: b.x0 - d, y0: b.y0 - d, x1: b.x1 + d, y1: b.y1 + d });
function circleHitsBox(cx: number, cy: number, r: number, b: Box) {
  const nx = Math.max(b.x0, Math.min(cx, b.x1));
  const ny = Math.max(b.y0, Math.min(cy, b.y1));
  return Math.hypot(cx - nx, cy - ny) < r;
}
const MIN_ARC_GAP = 14;
/** A badge further than this from its arc reads as somebody else's label. */
const MAX_BADGE_GAP = 30;
function segDist(s: { a: Pt; b: Pt }, x: number, y: number) {
  const dx = s.b[0] - s.a[0];
  const dy = s.b[1] - s.a[1];
  const L = dx * dx + dy * dy || 1;
  const t = Math.max(0, Math.min(1, ((x - s.a[0]) * dx + (y - s.a[1]) * dy) / L));
  return Math.hypot(s.a[0] + t * dx - x, s.a[1] + t * dy - y);
}
function segsCross(p: { a: Pt; b: Pt }, q: { a: Pt; b: Pt }) {
  const o = (a: Pt, b: Pt, c: Pt) => Math.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
  return o(p.a, p.b, q.a) !== o(p.a, p.b, q.b) && o(q.a, q.b, p.a) !== o(q.a, q.b, p.b);
}
const quad = (a: Pt, c: Pt, b: Pt, t: number): Pt => [
  (1 - t) * (1 - t) * a[0] + 2 * (1 - t) * t * c[0] + t * t * b[0],
  (1 - t) * (1 - t) * a[1] + 2 * (1 - t) * t * c[1] + t * t * b[1],
];

// ------------------------------------------------------------------ layout
export interface PlacedPoint {
  m: Model;
  x: number;
  y: number;
  xVal: number;
  yVal: number;
  r: number;
  full: boolean;
  hero: boolean;
}
export interface PlacedLabel {
  id: string;
  box: Box;
  anchor: 'start' | 'end' | 'middle';
  name: string;
  sub: string | null;
  leader: Seg | null;
}
export interface ArrowGeom {
  key: string;
  a: Pt;
  c: Pt;
  b: Pt;
  badge: Box;
  text: string;
  /** Point on the arc the badge is read against. */
  anchor: Pt;
  /** Minimum distance from the arc interior to any frontier/plateau line. */
  clearance: number;
}
export interface ParetoLayout {
  points: PlacedPoint[];
  labels: PlacedLabel[];
  arrows: ArrowGeom[];
  front: Set<string>;
  frontLine: string;
  area: string;
  plateaus: Seg[];
  obstacles: Seg[];
  xDomain: [number, number];
  yDomain: [number, number];
  xticks: number[];
  yticks: number[];
  hiddenPartial: number;
  partialSets: number | null;
}

type Dir = 'E' | 'W' | 'N' | 'S' | 'NE' | 'NW' | 'SE' | 'SW';
const DIRS: Dir[] = ['E', 'W', 'N', 'S', 'NE', 'SE', 'NW', 'SW'];
const GAPS = [5, 15, 27, 40];
const PREFER: Record<ParetoMode, Record<string, Dir>> = {
  macro: { 'Osler-9B': 'N', 'Osler-4B': 'NW', 'pplx-27B': 'W', 'd3-flash': 'W', 'pplx-flash': 'W', 'MedDecider-4B': 'S' },
  general: { 'Osler-9B': 'N', 'pplx-27B': 'S', 'Osler-4B': 'S', 'pplx-flash': 'N', 'MedDecider-4B': 'W' },
  tradeoff: { 'Osler-9B': 'N', 'pplx-27B': 'S', 'Osler-4B': 'W' },
};

function candBox(p: PlacedPoint, dir: Dir, g: number, w: number, h: number): { box: Box; anchor: PlacedLabel['anchor'] } {
  const d = 0.72; // diagonal factor
  let x0: number;
  let y0: number;
  switch (dir) {
    case 'E':
      x0 = p.x + p.r + g;
      y0 = p.y - h / 2;
      break;
    case 'W':
      x0 = p.x - p.r - g - w;
      y0 = p.y - h / 2;
      break;
    case 'N':
      x0 = p.x - w / 2;
      y0 = p.y - p.r - g - h;
      break;
    case 'S':
      x0 = p.x - w / 2;
      y0 = p.y + p.r + g;
      break;
    case 'NE':
      x0 = p.x + (p.r + g) * d;
      y0 = p.y - (p.r + g) * d - h;
      break;
    case 'SE':
      x0 = p.x + (p.r + g) * d;
      y0 = p.y + (p.r + g) * d;
      break;
    case 'NW':
      x0 = p.x - (p.r + g) * d - w;
      y0 = p.y - (p.r + g) * d - h;
      break;
    case 'SW':
      x0 = p.x - (p.r + g) * d - w;
      y0 = p.y + (p.r + g) * d;
      break;
  }
  const anchor = dir === 'N' || dir === 'S' ? 'middle' : dir.includes('W') ? 'end' : 'start';
  return { box: { x0, y0, x1: x0 + w, y1: y0 + h }, anchor };
}

/** Leader from the marker edge to the nearest point of the label box. */
function leaderFor(p: PlacedPoint, b: Box): Seg {
  const tx = Math.max(b.x0, Math.min(p.x, b.x1));
  const ty = Math.max(b.y0, Math.min(p.y, b.y1));
  const len = Math.hypot(tx - p.x, ty - p.y) || 1;
  const ux = (tx - p.x) / len;
  const uy = (ty - p.y) / len;
  return { a: [p.x + ux * (p.r + 2.5), p.y + uy * (p.r + 2.5)], b: [tx - ux * 2, ty - uy * 2], kind: 'leader' };
}

const inBounds = (b: Box) => b.x0 >= 4 && b.x1 <= IW + M.r - 4 && b.y0 >= -M.t + 4 && b.y1 <= IH - 4;

/** Count every way a label box (or its leader) touches something else. */
function labelConflicts(
  self: PlacedPoint,
  box: Box,
  leader: Seg | null,
  points: PlacedPoint[],
  segs: Seg[],
  taken: Box[],
): number {
  let n = 0;
  const pad = inflate(box, 2);
  for (const q of points) if (q.m.id !== self.m.id && circleHitsBox(q.x, q.y, q.r + 3, pad)) n++;
  if (circleHitsBox(self.x, self.y, self.r + 2, box)) n++;
  for (const s of segs) if (segHitsBox(s.a, s.b, pad)) n++;
  for (const t of taken) if (boxHit(pad, t)) n++;
  if (leader) {
    for (const t of taken) if (segHitsBox(leader.a, leader.b, t)) n++;
    for (const q of points) if (q.m.id !== self.m.id && circleHitsBox(q.x, q.y, q.r + 1, { x0: Math.min(leader.a[0], leader.b[0]), x1: Math.max(leader.a[0], leader.b[0]), y0: Math.min(leader.a[1], leader.b[1]), y1: Math.max(leader.a[1], leader.b[1]) }) && segNearCircle(leader, q)) n++;
  }
  if (!inBounds(box)) n++;
  // Without a leader, the label must sit nearer its own marker than any other marker.
  if (!leader) {
    const own = boxDist(box, self.x, self.y) - self.r;
    for (const q of points) if (q.m.id !== self.m.id && boxDist(box, q.x, q.y) - q.r < own + 2) n++;
  }
  return n;
}

function boxDist(b: Box, x: number, y: number) {
  return Math.hypot(x - Math.max(b.x0, Math.min(x, b.x1)), y - Math.max(b.y0, Math.min(y, b.y1)));
}

function segNearCircle(s: Seg, q: PlacedPoint) {
  const dx = s.b[0] - s.a[0];
  const dy = s.b[1] - s.a[1];
  const L = dx * dx + dy * dy || 1;
  const t = Math.max(0, Math.min(1, ((q.x - s.a[0]) * dx + (q.y - s.a[1]) * dy) / L));
  return Math.hypot(s.a[0] + t * dx - q.x, s.a[1] + t * dy - q.y) < q.r + 1;
}

export function computeLayout(mode: ParetoMode, size: Size, showPartial: boolean): ParetoLayout {
  const isEff = mode !== 'tradeoff';
  const hidePartial = mode !== 'macro' && !showPartial;

  // Raw points
  const raw: { m: Model; xVal: number; yVal: number; full: boolean }[] = [];
  const axisPts: { xVal: number; yVal: number }[] = [];
  let hiddenPartial = 0;
  const partialCov = new Set<number>();
  for (const m of models) {
    let p: { xVal: number; yVal: number; full: boolean } | null = null;
    if (mode === 'macro') {
      if (m.five_set_macro !== null) p = { xVal: m.params_b, yVal: m.five_set_macro, full: true };
    } else if (mode === 'general') {
      if (m.general_medical_avg !== null) {
        const cov = coverageOf(m, GENERAL_SETS);
        p = { xVal: m.params_b, yVal: m.general_medical_avg, full: cov === GENERAL_SETS.length };
        if (!p.full) partialCov.add(cov);
      }
    } else if (m.general_medical_avg !== null && m.ehr_docs_avg !== null) {
      const full = coverageOf(m, GENERAL_SETS) === GENERAL_SETS.length && coverageOf(m, EHR_SETS) === EHR_SETS.length;
      p = { xVal: m.general_medical_avg, yVal: m.ehr_docs_avg, full };
    }
    if (!p) continue;
    if (hidePartial && !p.full) {
      if (sizeOk(m, size)) hiddenPartial++;
      continue;
    }
    axisPts.push(p); // axes stay stable across size filters
    if (sizeOk(m, size)) raw.push({ m, ...p });
  }

  // Axes
  const xs = axisPts.map((p) => p.xVal);
  const ys = axisPts.map((p) => p.yVal);
  const hasSub3 = isEff && xs.length > 0 && Math.min(...xs) < 3.0;
  const x0 = isEff
    ? Math.log(hasSub3 ? 1.6 : 3.2)
    : hidePartial
      ? Math.floor((Math.min(...xs) - 0.01) * 100) / 100
      : Math.floor((Math.min(...xs) - 0.02) * 50) / 50;
  const x1 = isEff ? Math.log(32) : hidePartial ? Math.ceil((Math.max(...xs) + 0.01) * 100) / 100 : Math.ceil((Math.max(...xs) + 0.015) * 50) / 50;
  let y0: number;
  let y1: number;
  if (hidePartial && isEff) {
    y0 = Math.floor((Math.min(...ys) - 0.01) * 100) / 100;
    y1 = Math.ceil((Math.max(...ys) + 0.01) * 100) / 100;
  } else {
    y0 = Math.floor((Math.min(...ys) - 0.02) * 50) / 50;
    y1 = Math.ceil((Math.max(...ys) + 0.015) * 50) / 50;
  }
  const sx = (v: number) => (((isEff ? Math.log(v) : v) - x0) / (x1 - x0)) * IW;
  const sy = (v: number) => IH - ((v - y0) / (y1 - y0)) * IH;
  const xticks: number[] = isEff
    ? hasSub3
      ? [2, 4, 6, 9, 16, 27]
      : [4, 6, 8, 12, 18, 27]
    : (() => {
        const a: number[] = [];
        const st = x1 - x0 <= 0.12 ? 0.02 : 0.05;
        for (let v = Math.ceil(x0 / st - 1e-9) * st; v <= x1 + 1e-9; v += st) a.push(+v.toFixed(2));
        return a;
      })();
  const span = y1 - y0;
  const yStep = span > 0.28 ? 0.1 : span <= 0.12 ? 0.02 : 0.05;
  const yticks: number[] = [];
  for (let v = Math.ceil(y0 / yStep - 1e-9) * yStep; v <= y1 + 1e-9; v += yStep) yticks.push(+v.toFixed(2));

  // Points
  const points: PlacedPoint[] = raw.map((p) => {
    const hero = HEROES.has(p.m.id);
    return { ...p, x: sx(p.xVal), y: sy(p.yVal), hero, r: isEff ? (hero ? 8.5 : 5.5) : bubble(p.m.params_b) };
  });

  // Frontier
  const front = isEff
    ? frontierEfficiency(raw)
    : size === 'all'
      ? new Set(models.filter((m) => m.on_pareto_front).map((m) => m.id))
      : frontier2d(raw.map((p) => p.m));
  const fp = points.filter((p) => front.has(p.m.id)).sort((a, b) => a.x - b.x);
  const obstacles: Seg[] = [];
  const plateaus: Seg[] = [];
  let frontLine = '';
  let area = '';
  if (fp.length) {
    frontLine = fp.length > 1 ? fp.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(' ') : '';
    for (let i = 1; i < fp.length; i++) obstacles.push({ a: [fp[i - 1].x, fp[i - 1].y], b: [fp[i].x, fp[i].y], kind: 'frontier' });
    const poly = fp.map((p) => `L${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(' ');
    if (isEff) {
      // Highest frontier point is the ceiling; the dominated region extends right from it.
      const top = fp.reduce((a, b) => (b.y < a.y ? b : a));
      plateaus.push({ a: [top.x + top.r + 4, top.y], b: [IW, top.y], kind: 'plateau' });
      const last = fp[fp.length - 1];
      area = `M${fp[0].x.toFixed(2)},${IH} ${poly} L${IW},${last.y.toFixed(2)} L${IW},${IH} Z`;
    } else {
      const first = fp[0];
      const last = fp[fp.length - 1];
      area = `M0,${IH} L0,${first.y.toFixed(2)} ${poly} L${last.x.toFixed(2)},${IH} Z`;
    }
    obstacles.push(...plateaus.filter((s) => Math.hypot(s.b[0] - s.a[0], s.b[1] - s.a[1]) > 1));
  }

  // Training arrows: gentle quadratic arcs bulging to the right of the base→Osler chord.
  const byId = (id: string) => points.find((p) => p.m.id === id);
  const arrows: ArrowGeom[] = [];
  const badges: Box[] = [];
  const trim = (from: Pt, toward: Pt, d: number): Pt => {
    const l = Math.hypot(toward[0] - from[0], toward[1] - from[1]) || 1;
    return [from[0] + ((toward[0] - from[0]) / l) * d, from[1] + ((toward[1] - from[1]) / l) * d];
  };
  const frontSegs = obstacles.filter((s) => s.kind === 'frontier' || s.kind === 'plateau');
  /** Closest approach of an arc's interior to any frontier/plateau line. */
  const arcClearance = (g: { a: Pt; c: Pt; b: Pt }) => {
    let m = Infinity;
    for (let t = 0.15; t <= 0.851; t += 0.05) {
      const q = quad(g.a, g.c, g.b, t);
      for (const s of frontSegs) m = Math.min(m, segDist(s, q[0], q[1]));
    }
    return m;
  };
  const arc = (pa: PlacedPoint, pb: PlacedPoint, flip: boolean) => {
    // Gentle by default; bow wider when the chord runs along a frontier segment.
    // Falls back to bowing the other way if neither width clears the frontier.
    for (const f of [flip, !flip])
      for (const k of [0.16, 0.28, 0.4]) {
        const g = arcWith(pa, pb, f, k);
        if (arcClearance(g) >= MIN_ARC_GAP) return g;
      }
    return arcWith(pa, pb, flip, 0.16);
  };
  const arcWith = (pa: PlacedPoint, pb: PlacedPoint, flip: boolean, k: number) => {
    const dx = pb.x - pa.x;
    const dy = pb.y - pa.y;
    const len = Math.hypot(dx, dy) || 1;
    let nx = -dy / len;
    let ny = dx / len;
    if (nx < 0 !== flip) {
      nx = -nx;
      ny = -ny;
    }
    const bulge = Math.min(k > 0.16 ? 46 : 22, len * k);
    const c: Pt = [(pa.x + pb.x) / 2 + nx * bulge, (pa.y + pb.y) / 2 + ny * bulge];
    return { a: trim([pa.x, pa.y], c, pa.r + 4), c, b: trim([pb.x, pb.y], c, pb.r + 6), nx, ny, bulge };
  };
  const arcSegs = (key: string, g: { a: Pt; c: Pt; b: Pt }): Seg[] =>
    Array.from({ length: 16 }, (_, i) => ({ a: quad(g.a, g.c, g.b, i / 16), b: quad(g.a, g.c, g.b, (i + 1) / 16), kind: 'arrow' as const, owner: key }));
  // Pass 1: every arc (bulging right by default), so badges can avoid all of them.
  const curves: { key: string; pa: PlacedPoint; pb: PlacedPoint; text: string }[] = [];
  for (const [ia, ib] of ARROWS) {
    const pa = byId(ia);
    const pb = byId(ib);
    if (!pa || !pb) continue;
    if (Math.hypot(pb.x - pa.x, pb.y - pa.y) - pa.r - pb.r - 9 < 22) continue; // too short to read as an arrow
    const key = ia + ib;
    obstacles.push(...arcSegs(key, arc(pa, pb, false)));
    const delta = (pb.yVal - pa.yVal) * 100;
    curves.push({ key, pa, pb, text: `${delta >= 0 ? '+' : '−'}${Math.abs(delta).toFixed(1)} pts` });
  }
  // Pass 2: a delta badge beside each arc, clear of markers, lines, other arcs and badges.
  // If no slot fits, the arc bulges the other way and the search repeats.
  let lastAnchor: Pt = [0, 0];
  const findBadge = (key: string, g: ReturnType<typeof arc>, text: string): Box | null => {
    const bw = text.length * BADGE_CW + 12;
    const bh = 16;
    for (const extra of [0, 12])
      for (const t of [0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74, 0.18, 0.82])
        for (const side of [1, -1]) {
          const mp = quad(g.a, g.c, g.b, t);
          // Outside of the bulge sits clear of the arc; the inside needs to clear the chord too.
          const off = (side > 0 ? 7 : g.bulge + 7) + extra;
          const cx = mp[0] + side * g.nx * (off + bw / 2);
          const cy = mp[1] + side * g.ny * (off + bh / 2);
          const cand = { x0: cx - bw / 2, x1: cx + bw / 2, y0: cy - bh / 2, y1: cy + bh / 2 };
          const sight: Seg = { a: mp, b: [cx, cy], kind: 'leader' };
          const clash =
            !inBounds(cand) ||
            boxDist(cand, mp[0], mp[1]) > MAX_BADGE_GAP ||
            obstacles.some((s) => s.owner !== key && segsCross(sight, s)) ||
            points.some((q) => circleHitsBox(q.x, q.y, q.r + 3, cand)) ||
            obstacles.some((s) => s.owner !== key && segHitsBox(s.a, s.b, inflate(cand, 2))) ||
            badges.some((o) => boxHit(o, inflate(cand, 2)));
          if (!clash) {
            lastAnchor = mp;
            return cand;
          }
        }
    return null;
  };
  for (const { key, pa, pb, text } of curves) {
    let g = arc(pa, pb, false);
    let badge = findBadge(key, g, text);
    let anchor = lastAnchor;
    if (!badge) {
      const flipped = arc(pa, pb, true);
      const others = obstacles.filter((s) => s.owner !== key);
      const fb = (() => {
        obstacles.length = 0;
        obstacles.push(...others, ...arcSegs(key, flipped));
        return findBadge(key, flipped, text);
      })();
      if (fb) {
        g = flipped;
        badge = fb;
        anchor = lastAnchor;
      } else {
        obstacles.length = 0;
        obstacles.push(...others, ...arcSegs(key, g));
        // Last resort: the pill sits on its own arc, interrupting the dash.
        const bw = text.length * BADGE_CW + 12;
        const mp = quad(g.a, g.c, g.b, 0.5);
        badge = { x0: mp[0] - bw / 2, x1: mp[0] + bw / 2, y0: mp[1] - 8, y1: mp[1] + 8 };
        anchor = mp;
      }
    }
    badges.push(badge);
    arrows.push({ key, a: g.a, c: g.c, b: g.b, badge, text, anchor, clearance: arcClearance(g) });
  }

  // Labels: heroes first, then by vertical position; each tries 8 directions × 4 distances.
  const pref = PREFER[mode];
  const order = [...points].sort((a, b) => Number(b.hero) - Number(a.hero) || a.y - b.y);
  const taken: Box[] = [...badges];
  const segs: Seg[] = [...obstacles];
  const labels: PlacedLabel[] = [];
  for (const p of order) {
    const sub = isEff && p.hero ? `${p.yVal.toFixed(3)}${p.m.peak_vram_gb !== null ? ` · ${p.m.peak_vram_gb.toFixed(1)} GB` : ''}` : null;
    const w = Math.max(p.m.id.length * NAME_CW, sub ? sub.length * SUB_CW : 0) + 2;
    const h = sub ? 26 : 13;
    let best: { cost: number; box: Box; anchor: PlacedLabel['anchor']; leader: Seg | null } | null = null;
    GAPS.forEach((g, gi) => {
      DIRS.forEach((dir, di) => {
        const { box, anchor } = candBox(p, dir, g, w, h);
        const leader = gi > 0 ? leaderFor(p, box) : null;
        const n = labelConflicts(p, box, leader, points, segs, taken);
        const cost = n * 1000 + gi * 8 + (pref[p.m.id] === dir ? 0 : 3) + di * 0.2;
        if (!best || cost < best.cost) best = { cost, box, anchor, leader };
      });
    });
    const b = best!;
    taken.push(b.box);
    if (b.leader) segs.push(b.leader);
    labels.push({ id: p.m.id, box: b.box, anchor: b.anchor, name: p.m.id, sub, leader: b.leader });
  }

  return {
    points,
    labels,
    arrows,
    front,
    frontLine,
    area,
    plateaus,
    obstacles,
    xDomain: [x0, x1],
    yDomain: [y0, y1],
    xticks,
    yticks,
    hiddenPartial,
    partialSets: partialCov.size === 1 ? [...partialCov][0] : null,
  };
}

/** Test helper: every label overlap with a marker, line, badge, leader or another label. */
export function layoutCollisions(L: ParetoLayout): string[] {
  const out: string[] = [];
  const leaders = L.labels.flatMap((l) => (l.leader ? [{ id: l.id, s: l.leader }] : []));
  for (const l of L.labels) {
    const self = L.points.find((p) => p.m.id === l.id)!;
    for (const q of L.points) if (q.m.id !== l.id && circleHitsBox(q.x, q.y, q.r + 1, l.box)) out.push(`${l.id} label × ${q.m.id} marker`);
    for (const s of L.obstacles) if (segHitsBox(s.a, s.b, l.box)) out.push(`${l.id} label × ${s.kind}`);
    for (const k of leaders) if (k.id !== l.id && segHitsBox(k.s.a, k.s.b, l.box)) out.push(`${l.id} label × ${k.id} leader`);
    for (const a of L.arrows) if (boxHit(a.badge, l.box)) out.push(`${l.id} label × badge ${a.text}`);
    for (const o of L.labels) if (o.id < l.id && boxHit(o.box, l.box)) out.push(`${l.id} label × ${o.id} label`);
    if (circleHitsBox(self.x, self.y, self.r, l.box)) out.push(`${l.id} label × own marker`);
    if (!inBounds(l.box)) out.push(`${l.id} label out of bounds`);
  }
  for (const a of L.arrows) {
    for (const q of L.points) if (circleHitsBox(q.x, q.y, q.r + 1, a.badge)) out.push(`badge ${a.text} × ${q.m.id}`);
    for (const s of L.obstacles) if (s.owner !== a.key && segHitsBox(s.a, s.b, a.badge)) out.push(`badge ${a.text} × ${s.kind}`);
    const c: Pt = [(a.badge.x0 + a.badge.x1) / 2, (a.badge.y0 + a.badge.y1) / 2];
    for (const s of L.obstacles) if (s.owner !== a.key && segsCross({ a: a.anchor, b: c }, s)) out.push(`badge ${a.text} cut off from its arc by ${s.kind}`);
    if (boxDist(a.badge, a.anchor[0], a.anchor[1]) > MAX_BADGE_GAP) out.push(`badge ${a.text} detached from its arc`);
    if (a.clearance < MIN_ARC_GAP) out.push(`arc ${a.key} within ${a.clearance.toFixed(1)}px of the frontier`);
  }
  return out;
}

const MODE_COPY: Record<ParetoMode, { title: string; italic: string; lede: string; xLabel: string; yLabel: string; frontLabel: string }> = {
  macro: {
    title: 'Efficiency vs. 5-set macro',
    italic: 'frontier',
    lede: 'Model size (log scale, smaller is faster & cheaper) vs. 5-set macro accuracy across all 14 full-suite models. Both Osler-4B and Osler-9B sit on the frontier, and Osler-9B outperforms both elephant-1 (+5.4 pts) and pplx-27B (+2.0 pts) at 3.1× less VRAM.',
    xLabel: '← smaller / faster · Parameters (billions, log scale)',
    yLabel: '5-Set Macro Accuracy (higher is better) →',
    frontLabel: 'Efficiency–accuracy Pareto front (upper-left is better)',
  },
  general: {
    title: 'Efficiency vs. general medical QA',
    italic: '(zero EHR)',
    lede: 'Model size vs. mean accuracy over Fresh Tier-2, Medical Exams, and External Panel only — zero EHR or MIMIC tasks. Osler-9B (8.39B, 33.7 ms) still sits on the size–accuracy frontier alongside elephant-1 (8.95B, 75.4 ms) and pplx-27B.',
    xLabel: '← smaller / faster · Parameters (billions, log scale)',
    yLabel: 'General Medical QA (mean of 3 sets) →',
    frontLabel: 'Size–accuracy Pareto front (full 3-set models)',
  },
  tradeoff: {
    title: 'General medical QA',
    italic: 'vs. EHR & clinical docs',
    lede: 'X = mean accuracy over Fresh Tier-2, Medical Exams, and External Panel. Y = mean over Clinical Docs and MIMIC EHR. Bubble area tracks parameter count; arrows show each Osler model’s gain over its zero-shot base.',
    xLabel: 'General Medical QA (mean accuracy) →',
    yLabel: 'EHR & Clinical Docs (mean accuracy) →',
    frontLabel: '2-axis capability Pareto front (upper-right is better)',
  },
};

const HALO = { stroke: C.card, strokeWidth: 4, strokeLinejoin: 'round' as const, paintOrder: 'stroke' as const };

export function Pareto({
  initialSize = 'all',
  initialMode = 'macro',
  initialPartial = false,
}: {
  initialSize?: Size;
  initialMode?: ParetoMode;
  initialPartial?: boolean;
}) {
  const [mode, setMode] = useState<ParetoMode>(initialMode);
  const [size, setSize] = useState<Size>(initialSize);
  const [showPartial, setShowPartial] = useState(initialPartial);
  const [hover, setHover] = useState<string | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const uid = useId().replace(/:/g, '');

  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollLeft = mode === 'tradeoff' ? el.scrollWidth : 0;
  }, [mode]);

  const isEff = mode !== 'tradeoff';
  const L = useMemo(() => computeLayout(mode, size, showPartial), [mode, size, showPartial]);
  const [x0, x1] = L.xDomain;
  const [y0, y1] = L.yDomain;
  const sx = (v: number) => (((isEff ? Math.log(v) : v) - x0) / (x1 - x0)) * IW;
  const sy = (v: number) => IH - ((v - y0) / (y1 - y0)) * IH;

  const hovered = L.points.find((p) => p.m.id === hover);
  const copy = MODE_COPY[mode];
  const hasPartial = L.points.some((p) => !p.full);
  const partialLabel = `Include partial ${mode === 'general' && L.partialSets !== null ? `${L.partialSets}-set` : '-coverage'} models`.replace(' -', '-');

  // Dynamic values for capability callouts
  const { o9, o4, p27, mr80, mr50 } = derived;
  const mednli9 = o9 ? metric(o9, 'mednli_test', 'accuracy') : null;
  const mednli4 = o4 ? metric(o4, 'mednli_test', 'accuracy') : null;
  const mednli27 = p27 ? metric(p27, 'mednli_test', 'accuracy') : null;
  const fresh9 = o9 ? metric(o9, 'confirm_general', 'accuracy') : null;
  const panelEce9 = o9 ? metric(o9, 'panel', 'ece') : null;
  const ehrGain9 = o9?.ehr_docs_avg != null && p27?.ehr_docs_avg != null ? (o9.ehr_docs_avg - p27.ehr_docs_avg) * 100 : null;
  const ehrGain4 = o4?.ehr_docs_avg != null && p27?.ehr_docs_avg != null ? (o4.ehr_docs_avg - p27.ehr_docs_avg) * 100 : null;

  return (
    <section id="pareto" className="section py-20">
      <SectionHeader
        eyebrow="Pareto frontier"
        title={
          <>
            {copy.title} <span className="italic text-muted">{copy.italic}</span>
          </>
        }
        lede={copy.lede}
      />

      <div className="card relative overflow-hidden">
        {/* Toolbar */}
        <div className="flex flex-col gap-3 border-b border-line px-4 py-3 sm:px-5 lg:flex-row lg:items-center lg:justify-between">
          <Pills
            size="sm"
            label="Axes"
            value={mode}
            onChange={setMode}
            options={[
              { value: 'macro', label: 'Size vs. 5-Set Macro' },
              { value: 'general', label: 'Size vs. General QA' },
              { value: 'tradeoff', label: 'General QA vs. EHR' },
            ]}
          />
          <div className="flex flex-wrap items-center gap-3 whitespace-nowrap lg:flex-nowrap">
            {mode !== 'macro' && (
              <>
                <button
                  type="button"
                  role="switch"
                  aria-checked={showPartial}
                  onClick={() => setShowPartial((v) => !v)}
                  className="group inline-flex items-center gap-2 text-[12px] text-muted transition-colors hover:text-ink"
                >
                  <span
                    className={`relative inline-flex h-[16px] w-[28px] shrink-0 items-center rounded-full border transition-colors ${
                      showPartial ? 'border-ink bg-ink' : 'border-line bg-subtle'
                    }`}
                  >
                    <span
                      className={`absolute h-[10px] w-[10px] rounded-full shadow-sm transition-transform ${
                        showPartial ? 'translate-x-[14px] bg-canvas' : 'translate-x-[2px] bg-muted'
                      }`}
                    />
                  </span>
                  {partialLabel}
                  {!showPartial && L.hiddenPartial > 0 && <span className="num text-[11px] text-muted/80">({L.hiddenPartial} hidden)</span>}
                </button>
                <span className="hidden h-5 w-px bg-line sm:block" />
              </>
            )}
            <Pills
              size="sm"
              label="Size filter"
              value={size}
              onChange={setSize}
              options={[
                { value: 'all', label: 'All' },
                { value: 'le10', label: '≤10B' },
                { value: 'le4', label: '≤4B' },
              ]}
            />
          </div>
        </div>

        <div className="p-3 sm:p-6">
          <div ref={scroller} className="-mx-3 overflow-x-auto px-3 sm:mx-0 sm:px-0">
            <div className="relative min-w-[640px]">
              <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={`Pareto scatter: ${copy.title}`}>
                <defs>
                  <marker id={`${uid}-ah`} viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                    <path d="M0.5,1 L9,5 L0.5,9 L2.6,5 Z" fill={C.ink} fillOpacity={0.62} />
                  </marker>
                  <linearGradient id={`${uid}-fill`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={C.o9} stopOpacity={0.14} />
                    <stop offset="70%" stopColor={C.o9} stopOpacity={0.03} />
                    <stop offset="100%" stopColor={C.o9} stopOpacity={0} />
                  </linearGradient>
                </defs>
                <g transform={`translate(${M.l},${M.t})`}>
                  {/* Axes & grid */}
                  <g className="chart-axis">
                    {L.xticks.map((t) => (
                      <g key={`x${t}`}>
                        <line className="chart-grid" x1={sx(t)} x2={sx(t)} y1={0} y2={IH} strokeDasharray="1 4" strokeLinecap="round" />
                        <line x1={sx(t)} x2={sx(t)} y1={IH} y2={IH + 4} stroke={C.line} />
                        <text x={sx(t)} y={IH + 18} textAnchor="middle">
                          {isEff ? `${t}B` : t.toFixed(2)}
                        </text>
                      </g>
                    ))}
                    {L.yticks.map((t) => (
                      <g key={`y${t}`}>
                        <line className="chart-grid" x1={0} x2={IW} y1={sy(t)} y2={sy(t)} strokeDasharray="1 4" strokeLinecap="round" />
                        <text x={-10} y={sy(t) + 3.5} textAnchor="end">
                          {t.toFixed(2)}
                        </text>
                      </g>
                    ))}
                    <line x1={0} x2={IW} y1={IH} y2={IH} stroke={C.line} />
                    <line x1={0} x2={0} y1={0} y2={IH} stroke={C.line} />
                  </g>
                  <text x={IW / 2} y={IH + 46} textAnchor="middle" className="fill-muted font-sans text-[12px]">
                    {copy.xLabel}
                  </text>
                  <text transform={`translate(${-48},${IH / 2}) rotate(-90)`} textAnchor="middle" className="fill-muted font-sans text-[12px]">
                    {copy.yLabel}
                  </text>

                  {/* Frontier: gradient region, dashed plateau, crisp polyline */}
                  {L.area && <path d={L.area} fill={`url(#${uid}-fill)`} />}
                  {L.plateaus.map((s, i) => (
                    <line
                      key={`pl${i}`}
                      x1={s.a[0]}
                      y1={s.a[1]}
                      x2={s.b[0]}
                      y2={s.b[1]}
                      stroke={C.ink}
                      strokeOpacity={0.4}
                      strokeWidth={1.2}
                      strokeDasharray="4 4"
                      strokeLinecap="round"
                    />
                  ))}
                  {L.frontLine && (
                    <path d={L.frontLine} fill="none" stroke={C.ink} strokeOpacity={0.62} strokeWidth={1.6} strokeLinejoin="round" strokeLinecap="round" />
                  )}

                  {/* Hover crosshair */}
                  {hovered && (
                    <g pointerEvents="none">
                      <line x1={hovered.x} x2={hovered.x} y1={hovered.y + hovered.r + 2} y2={IH} stroke={C.ink} strokeOpacity={0.35} strokeDasharray="2 3" />
                      <line x1={0} x2={hovered.x - hovered.r - 2} y1={hovered.y} y2={hovered.y} stroke={C.ink} strokeOpacity={0.35} strokeDasharray="2 3" />
                    </g>
                  )}

                  {/* Training-gain arrows + delta badges */}
                  {L.arrows.map((a) => (
                    <g key={a.key} pointerEvents="none" style={{ opacity: hover ? 0.35 : 1, transition: 'opacity 150ms' }}>
                      <path
                        d={`M${a.a[0]},${a.a[1]} Q${a.c[0]},${a.c[1]} ${a.b[0]},${a.b[1]}`}
                        fill="none"
                        stroke={C.ink}
                        strokeOpacity={0.5}
                        strokeWidth={1.25}
                        strokeDasharray="4 3.5"
                        strokeLinecap="round"
                        markerEnd={`url(#${uid}-ah)`}
                      />
                      <rect
                        x={a.badge.x0}
                        y={a.badge.y0}
                        width={a.badge.x1 - a.badge.x0}
                        height={a.badge.y1 - a.badge.y0}
                        rx={8}
                        fill={C.card}
                        stroke={C.o9}
                        strokeOpacity={0.45}
                      />
                      <text
                        x={(a.badge.x0 + a.badge.x1) / 2}
                        y={a.badge.y1 - 4.5}
                        textAnchor="middle"
                        className="font-mono text-[10px] font-semibold"
                        style={{ fontVariantNumeric: 'tabular-nums' }}
                        fill={C.o9}
                      >
                        {a.text}
                      </text>
                    </g>
                  ))}

                  {/* Markers */}
                  {L.points.map((p) => {
                    const col = colorFor(p.m);
                    const dim = hover && hover !== p.m.id;
                    const ring = p.m.is_osler;
                    return (
                      <g
                        key={p.m.id}
                        tabIndex={0}
                        role="button"
                        aria-label={`${p.m.id}: ${isEff ? `${p.m.params_b.toFixed(2)}B` : fmt(p.xVal)}, ${fmt(p.yVal)}`}
                        onMouseEnter={() => setHover(p.m.id)}
                        onMouseLeave={() => setHover(null)}
                        onFocus={() => setHover(p.m.id)}
                        onBlur={() => setHover(null)}
                        className="cursor-pointer outline-none"
                        style={{ opacity: dim ? 0.3 : 1, transition: 'opacity 150ms' }}
                      >
                        <circle cx={p.x} cy={p.y} r={p.r + 9} fill="transparent" />
                        {ring && (
                          <>
                            <circle cx={p.x} cy={p.y} r={p.r + 5} fill={col} fillOpacity={0.1} />
                            <circle cx={p.x} cy={p.y} r={p.r + 5} fill="none" stroke={col} strokeOpacity={0.45} strokeWidth={1} />
                          </>
                        )}
                        <circle
                          cx={p.x}
                          cy={p.y}
                          r={p.r}
                          fill={p.full ? col : C.card}
                          fillOpacity={p.full ? (p.hero ? 1 : 0.7) : 1}
                          stroke={p.full ? C.card : col}
                          strokeWidth={p.full ? 2 : 1.5}
                          strokeDasharray={p.full ? undefined : '2.5 2'}
                        />
                        {hover === p.m.id && <circle cx={p.x} cy={p.y} r={p.r + 2.5} fill="none" stroke={col} strokeWidth={1.5} />}
                      </g>
                    );
                  })}

                  {/* Labels last so nothing paints over them */}
                  <g pointerEvents="none">
                    {L.labels.map((l) => {
                      const p = L.points.find((q) => q.m.id === l.id)!;
                      const dim = hover && hover !== l.id;
                      const tx = l.anchor === 'start' ? l.box.x0 : l.anchor === 'end' ? l.box.x1 : (l.box.x0 + l.box.x1) / 2;
                      const isFront = L.front.has(l.id);
                      return (
                        <g key={l.id} style={{ opacity: dim ? 0.3 : 1, transition: 'opacity 150ms' }}>
                          {l.leader && (
                            <line x1={l.leader.a[0]} y1={l.leader.a[1]} x2={l.leader.b[0]} y2={l.leader.b[1]} stroke={C.muted} strokeOpacity={0.7} strokeWidth={0.9} />
                          )}
                          <text
                            x={tx}
                            y={l.box.y0 + 10}
                            textAnchor={l.anchor}
                            className={`font-mono text-[11px] ${p.m.is_osler || p.hero ? 'font-semibold' : ''}`}
                            fill={p.m.is_osler || p.hero || isFront ? C.ink : C.muted}
                            {...HALO}
                          >
                            {l.name}
                          </text>
                          {l.sub && (
                            <text
                              x={tx}
                              y={l.box.y0 + 23}
                              textAnchor={l.anchor}
                              className="font-mono text-[10px]"
                              style={{ fontVariantNumeric: 'tabular-nums' }}
                              fill={C.muted}
                              {...HALO}
                            >
                              {l.sub}
                            </text>
                          )}
                        </g>
                      );
                    })}
                  </g>
                </g>
              </svg>

              {hovered && (
                <div
                  className="pointer-events-none absolute z-10 w-64 rounded-xl border border-line bg-card/95 p-3.5 text-[12px] shadow-xl backdrop-blur"
                  style={{
                    left: `${((hovered.x + M.l) / W) * 100}%`,
                    top: `${((hovered.y + M.t) / H) * 100}%`,
                    transform: `translate(${hovered.x > IW * 0.6 ? 'calc(-100% - 18px)' : '18px'}, -50%)`,
                  }}
                >
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 font-semibold text-ink">
                      <span className="h-2 w-2 rounded-full" style={{ background: colorFor(hovered.m) }} />
                      {hovered.m.id}
                    </span>
                    <TierBadge tier={hovered.m.verification_tier} />
                  </div>
                  <div className="mb-2 text-[11px] text-muted">{hovered.m.role}</div>
                  <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
                    <dt className="text-muted">5-set macro</dt>
                    <dd className="num text-right text-ink">{hovered.m.five_set_macro !== null ? fmt(hovered.m.five_set_macro) : 'NOT MEASURED'}</dd>
                    <dt className="text-muted">General QA</dt>
                    <dd className="num text-right text-ink">
                      {fmt(hovered.m.general_medical_avg)}
                      <span className="ml-1 text-muted">
                        ({coverageOf(hovered.m, GENERAL_SETS)}/{GENERAL_SETS.length})
                      </span>
                    </dd>
                    <dt className="text-muted">EHR &amp; Docs</dt>
                    <dd className="num text-right text-ink">
                      {fmt(hovered.m.ehr_docs_avg)}
                      <span className="ml-1 text-muted">
                        ({coverageOf(hovered.m, EHR_SETS)}/{EHR_SETS.length})
                      </span>
                    </dd>
                    <dt className="text-muted">Params</dt>
                    <dd className="num text-right text-ink">{hovered.m.params_b.toFixed(2)}B</dd>
                    <dt className="text-muted">p50 (b=1)</dt>
                    <dd className="num text-right text-ink">{hovered.m.p50_ms_b1 !== null ? `${hovered.m.p50_ms_b1.toFixed(2)} ms` : 'NOT MEASURED'}</dd>
                    <dt className="text-muted">Peak VRAM</dt>
                    <dd className="num text-right text-ink">{hovered.m.peak_vram_gb !== null ? `${hovered.m.peak_vram_gb.toFixed(2)} GB` : 'NOT MEASURED'}</dd>
                  </dl>
                  {!hovered.full && (
                    <p className="mt-2 border-t border-line pt-2 text-[11px] leading-snug text-warn">
                      Partial coverage: excluded from the frontier; missing cells are never imputed.
                    </p>
                  )}
                </div>
              )}
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-line px-2 pt-4 text-[12px] text-muted">
            <span className="flex items-center gap-1.5">
              <svg width="24" height="12" aria-hidden>
                <path d="M1,10 L10,5 L23,2" stroke={C.ink} strokeOpacity={0.62} fill="none" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              {copy.frontLabel}
            </span>
            {isEff && (
            <span className="flex items-center gap-1.5">
              <svg width="24" height="10" aria-hidden>
                <line x1="1" y1="5" x2="23" y2="5" stroke={C.ink} strokeOpacity={0.4} strokeDasharray="4 4" strokeWidth="1.2" strokeLinecap="round" />
              </svg>
              Dominance plateau (everything below-right is beaten)
            </span>
            )}
            {L.arrows.length > 0 && (
              <span className="flex items-center gap-1.5">
                <svg width="26" height="12" aria-hidden>
                  <path d="M1,10 Q13,0 24,6" stroke={C.ink} strokeOpacity={0.5} strokeDasharray="4 3.5" fill="none" strokeWidth="1.25" />
                </svg>
                Zero-shot base → Osler (training gain)
              </span>
            )}
            {hasPartial && (
              <span className="flex items-center gap-1.5">
                <svg width="12" height="12" aria-hidden>
                  <circle cx="6" cy="6" r="4.5" fill="none" stroke={C.muted} strokeDasharray="2.5 2" strokeWidth="1.5" />
                </svg>
                Hollow = partial coverage (excluded from frontier)
              </span>
            )}
            <a
              href={`${links.github}/blob/main/docs/leaderboard.md`}
              target="_blank"
              rel="noreferrer"
              className="ml-auto inline-flex items-center gap-1 text-[11px] text-muted transition hover:text-accent"
            >
              Full benchmark report <ArrowUpRight size={12} />
            </a>
          </div>
        </div>
      </div>

      <div className="mt-4 grid gap-3 lg:grid-cols-3">
        <div className="card border-t-2 border-t-accent p-5">
          <div className="mb-2 flex items-center gap-2 text-[13.5px] font-semibold text-ink">
            <Cpu size={15} className="text-accent" /> Both sizes on the efficiency frontier
          </div>
          <p className="text-[13px] leading-relaxed text-muted">
            On <strong className="font-medium text-ink">Size / VRAM vs. 5-Set Macro</strong>, <strong className="font-medium text-ink">Osler-4B</strong>{' '}
            (<span className="num text-ink">{fmt(o4?.five_set_macro)}</span>, <span className="num text-ink">9.6 GB</span>) and{' '}
            <strong className="font-medium text-ink">Osler-9B</strong> (<span className="num text-ink">{fmt(o9?.five_set_macro)}</span>,{' '}
            <span className="num text-ink">17.3 GB</span>) define the frontier — Osler-9B strictly outperforms{' '}
            <code className="num">pplx-27B</code> (<span className="num text-ink">{fmt(p27?.five_set_macro)}</span>, 52.9 GB) at 3.1× less VRAM.
          </p>
        </div>

        <div className="card border-t-2 border-t-accent p-5">
          <div className="mb-2 flex items-center gap-2 text-[13.5px] font-semibold text-ink">
            <Compass size={15} className="text-accent" /> Strong on general &amp; external benchmarks
          </div>
          <p className="text-[13px] leading-relaxed text-muted">
            Even with <strong className="font-medium text-ink">zero EHR sets</strong>, Osler-9B sits on the Size vs. General QA front (
            <span className="num text-ink">{fmt(o9?.general_medical_avg)}</span>), ranks <span className="num text-ink">#1</span> on Fresh Tier-2 (
            <span className="num text-ink">{fmt(fresh9)}</span>) and External Panel ECE (<span className="num text-ink">{fmt(panelEce9)}</span>), and
            both 9B (<span className="num text-ink">{fmt(mednli9)}</span>) and 4B (<span className="num text-ink">{fmt(mednli4)}</span>) beat{' '}
            <code className="num">pplx-27B</code> (<span className="num text-ink">{fmt(mednli27)}</span>) on independent MedNLI.
          </p>
        </div>

        <div className="card border-t-2 border-t-accent p-5">
          <div className="mb-2 flex items-center gap-2 text-[13.5px] font-semibold text-ink">
            <ShieldCheck size={15} className="text-accent" /> EHR mastery, 2–255 options &amp; abstention
          </div>
          <p className="text-[13px] leading-relaxed text-muted">
            Both sizes beat <code className="num">pplx-27B</code> on EHR &amp; Clinical Docs (
            <span className="num text-ink">+{ehrGain9?.toFixed(1)}</span> pts 9B, <span className="num text-ink">+{ehrGain4?.toFixed(1)}</span> pts 4B),
            score <strong className="font-medium text-ink">2–255 options</strong> natively without a 10-option cap, and reach{' '}
            <span className="num text-ink">{pct(mr80)}</span> accuracy at 80% coverage (<span className="num text-ink">{pct(mr50)}</span> at 50%) on
            Clinical Docs.
          </p>
        </div>
      </div>
    </section>
  );
}

/** Exposed for the SSR smoke test only. */
export const __paretoTest = { computeLayout, layoutCollisions };
