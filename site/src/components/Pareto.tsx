import { useEffect, useMemo, useRef, useState } from 'react';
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
const M = { t: 24, r: 30, b: 56, l: 64 };
const IW = W - M.l - M.r;
const IH = H - M.t - M.b;

const ARROWS: [string, string][] = [
  ['d3-flash', 'Osler-9B'],
  ['pplx-flash', 'Osler-4B'],
];

function radius(p: number) {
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

interface Placed {
  m: Model;
  x: number;
  y: number;
  xVal: number;
  yVal: number;
  r: number;
  full: boolean;
  lx: number;
  ly: number;
  anchor: 'start' | 'end' | 'middle';
}

function placeLabels(pts: Omit<Placed, 'lx' | 'ly' | 'anchor'>[], prefer: Record<string, number>): Placed[] {
  const boxes: { x0: number; x1: number; y0: number; y1: number }[] = [];
  pts.forEach((p) => boxes.push({ x0: p.x - p.r, x1: p.x + p.r, y0: p.y - p.r, y1: p.y + p.r }));
  const out: Placed[] = [];
  const order = [...pts].sort((a, b) => (b.m.is_osler ? 1 : 0) - (a.m.is_osler ? 1 : 0) || a.y - b.y);
  for (const p of order) {
    const w = p.m.id.length * 6.6 + 4;
    const h = 13;
    const cands: { lx: number; ly: number; anchor: Placed['anchor']; box: (typeof boxes)[number] }[] = [
      { lx: p.x + p.r + 6, ly: p.y + 4, anchor: 'start', box: { x0: p.x + p.r + 4, x1: p.x + p.r + 6 + w, y0: p.y - h / 2, y1: p.y + h / 2 } },
      { lx: p.x - p.r - 6, ly: p.y + 4, anchor: 'end', box: { x0: p.x - p.r - 6 - w, x1: p.x - p.r - 4, y0: p.y - h / 2, y1: p.y + h / 2 } },
      { lx: p.x, ly: p.y - p.r - 6, anchor: 'middle', box: { x0: p.x - w / 2, x1: p.x + w / 2, y0: p.y - p.r - 6 - h, y1: p.y - p.r - 4 } },
      { lx: p.x, ly: p.y + p.r + 14, anchor: 'middle', box: { x0: p.x - w / 2, x1: p.x + w / 2, y0: p.y + p.r + 2, y1: p.y + p.r + 16 } },
      { lx: p.x + p.r + 6, ly: p.y + 17, anchor: 'start', box: { x0: p.x + p.r + 4, x1: p.x + p.r + 6 + w, y0: p.y + 6, y1: p.y + 6 + h } },
      { lx: p.x + p.r + 6, ly: p.y - 9, anchor: 'start', box: { x0: p.x + p.r + 4, x1: p.x + p.r + 6 + w, y0: p.y - 9 - h, y1: p.y - 9 } },
      { lx: p.x - p.r - 6, ly: p.y + 17, anchor: 'end', box: { x0: p.x - p.r - 6 - w, x1: p.x - p.r - 4, y0: p.y + 6, y1: p.y + 6 + h } },
      { lx: p.x - p.r - 6, ly: p.y - 9, anchor: 'end', box: { x0: p.x - p.r - 6 - w, x1: p.x - p.r - 4, y0: p.y - 9 - h, y1: p.y - 9 } },
    ];
    const self = { x0: p.x - p.r, x1: p.x + p.r, y0: p.y - p.r, y1: p.y + p.r };
    const hit = (b: (typeof boxes)[number]) =>
      boxes.some(
        (o) => !(o.x0 === self.x0 && o.y0 === self.y0) && b.x0 < o.x1 && b.x1 > o.x0 && b.y0 < o.y1 && b.y1 > o.y0,
      ) ||
      b.x0 < 0 ||
      b.x1 > IW + M.r ||
      b.y0 < -M.t;
    const pref = prefer[p.m.id];
    const ordered = pref !== undefined ? [cands[pref], ...cands.filter((_, i) => i !== pref)] : cands;
    const pick = ordered.find((c) => !hit(c.box)) ?? ordered[0];
    boxes.push(pick.box);
    out.push({ ...p, lx: pick.lx, ly: pick.ly, anchor: pick.anchor });
  }
  return out;
}

const MODE_COPY: Record<ParetoMode, { title: string; italic: string; lede: string; xLabel: string; yLabel: string; frontLabel: string }> = {
  macro: {
    title: 'Efficiency vs. 5-set macro',
    italic: 'frontier',
    lede: 'Model size (log scale, smaller is faster & cheaper) vs. 5-set macro accuracy across all 8 full-suite models. Both Osler-4B and Osler-9B sit on the frontier, and Osler-9B outperforms pplx-27B at 3.1× less VRAM.',
    xLabel: 'Parameters (billions, log scale — smaller is faster/cheaper) →',
    yLabel: '5-Set Macro Accuracy (higher is better) →',
    frontLabel: 'Efficiency–accuracy Pareto front (upper-left is better)',
  },
  general: {
    title: 'Efficiency vs. general medical QA',
    italic: '(zero EHR)',
    lede: 'Model size vs. mean accuracy over Fresh Tier-2, Medical Exams, and External Panel only — zero EHR or MIMIC tasks. Osler-9B still sits on the size–accuracy frontier alongside pplx-27B.',
    xLabel: 'Parameters (billions, log scale — smaller is faster/cheaper) →',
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

export function Pareto({ initialSize = 'all', initialMode = 'macro' }: { initialSize?: Size; initialMode?: ParetoMode }) {
  const [mode, setMode] = useState<ParetoMode>(initialMode);
  const [size, setSize] = useState<Size>(initialSize);
  const [hover, setHover] = useState<string | null>(null);
  const scroller = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollLeft = mode === 'tradeoff' ? el.scrollWidth : 0;
  }, [mode]);

  const isEff = mode !== 'tradeoff';

  const rawPoints = useMemo(() => {
    const out: { m: Model; xVal: number; yVal: number; full: boolean }[] = [];
    for (const m of models) {
      if (!sizeOk(m, size)) continue;
      if (mode === 'macro') {
        if (m.five_set_macro === null) continue;
        out.push({ m, xVal: m.params_b, yVal: m.five_set_macro, full: true });
      } else if (mode === 'general') {
        if (m.general_medical_avg === null) continue;
        const full = coverageOf(m, GENERAL_SETS) === GENERAL_SETS.length;
        out.push({ m, xVal: m.params_b, yVal: m.general_medical_avg, full });
      } else {
        if (m.general_medical_avg === null || m.ehr_docs_avg === null) continue;
        const full = coverageOf(m, GENERAL_SETS) === GENERAL_SETS.length && coverageOf(m, EHR_SETS) === EHR_SETS.length;
        out.push({ m, xVal: m.general_medical_avg, yVal: m.ehr_docs_avg, full });
      }
    }
    return out;
  }, [mode, size]);

  // Keep axes stable across size filters using all plotted models for this mode.
  const allForAxes = useMemo(() => {
    const out: { xVal: number; yVal: number }[] = [];
    for (const m of models) {
      if (mode === 'macro' && m.five_set_macro !== null) out.push({ xVal: m.params_b, yVal: m.five_set_macro });
      if (mode === 'general' && m.general_medical_avg !== null) out.push({ xVal: m.params_b, yVal: m.general_medical_avg });
      if (mode === 'tradeoff' && m.general_medical_avg !== null && m.ehr_docs_avg !== null)
        out.push({ xVal: m.general_medical_avg, yVal: m.ehr_docs_avg });
    }
    return out;
  }, [mode]);

  const xs = allForAxes.map((p) => p.xVal);
  const ys = allForAxes.map((p) => p.yVal);

  const logMin = Math.log(mode === 'macro' ? 3.2 : 1.7);
  const logMax = Math.log(32);
  const x0 = isEff ? logMin : Math.floor((Math.min(...xs) - 0.02) * 50) / 50;
  const x1 = isEff ? logMax : Math.ceil((Math.max(...xs) + 0.015) * 50) / 50;
  const y0 = Math.floor((Math.min(...ys) - 0.02) * 50) / 50;
  const y1 = Math.ceil((Math.max(...ys) + 0.015) * 50) / 50;

  const sx = (v: number) => (((isEff ? Math.log(v) : v) - x0) / (x1 - x0)) * IW;
  const sy = (v: number) => IH - ((v - y0) / (y1 - y0)) * IH;

  const front = useMemo(() => {
    if (isEff) return frontierEfficiency(rawPoints);
    if (size === 'all') return new Set(models.filter((m) => m.on_pareto_front).map((m) => m.id));
    return frontier2d(rawPoints.map((p) => p.m));
  }, [isEff, rawPoints, size]);

  const prefer: Record<string, number> =
    mode === 'tradeoff'
      ? { 'Osler-9B': 2, 'pplx-27B': 3, 'Osler-4B': 1 }
      : { 'Osler-9B': 2, 'Osler-4B': 2, 'pplx-27B': 1, 'd3-flash': 0, 'pplx-flash': 1 };

  const placed = useMemo(
    () =>
      placeLabels(
        rawPoints.map((p) => ({
          ...p,
          x: sx(p.xVal),
          y: sy(p.yVal),
          r: isEff ? (p.m.is_osler ? 9.5 : p.m.id === 'pplx-27B' ? 9.5 : 7) : radius(p.m.params_b),
        })),
        prefer,
      ),
    [rawPoints, mode], // eslint-disable-line
  );

  const frontPts = placed.filter((p) => front.has(p.m.id)).sort((a, b) => a.x - b.x);

  // Staircase frontier path & shaded dominated region.
  let frontPath = '';
  let envelope = '';
  if (frontPts.length > 0) {
    if (isEff) {
      // Lower X is better, higher Y is better: staircase climbs up-and-right, then plateaus to right edge (IW).
      const segs = frontPts.map((p, i) => (i === 0 ? `M${p.x},${p.y}` : `L${p.x},${frontPts[i - 1].y} L${p.x},${p.y}`)).join(' ');
      const last = frontPts[frontPts.length - 1];
      frontPath = `${segs} L${IW},${last.y}`;
      envelope = `M${frontPts[0].x},${IH} L${frontPts[0].x},${frontPts[0].y} ` +
        frontPts.slice(1).map((p, i) => `L${p.x},${frontPts[i].y} L${p.x},${p.y}`).join(' ') +
        ` L${IW},${last.y} L${IW},${IH} Z`;
    } else {
      frontPath =
        frontPts.length > 1
          ? frontPts.map((p, i) => (i === 0 ? `M${p.x},${p.y}` : `L${p.x},${frontPts[i - 1].y} L${p.x},${p.y}`)).join(' ')
          : '';
      envelope =
        `M0,${frontPts[0].y} ` +
        frontPts.map((p, i) => (i === 0 ? `L${p.x},${p.y}` : `L${p.x},${frontPts[i - 1].y} L${p.x},${p.y}`)).join(' ') +
        ` L${frontPts[frontPts.length - 1].x},${IH} L0,${IH} Z`;
    }
  }

  const hovered = placed.find((p) => p.m.id === hover);
  const xticks: number[] = isEff
    ? (mode === 'macro' ? [4, 6, 8, 12, 18, 27] : [2, 4, 6, 9, 16, 27])
    : (() => {
        const a: number[] = [];
        for (let v = Math.ceil(x0 / 0.05 - 1e-9) * 0.05; v <= x1 + 1e-9; v += 0.05) a.push(+v.toFixed(2));
        return a;
      })();
  const yStep = y1 - y0 > 0.28 ? 0.1 : 0.05;
  const yticks: number[] = [];
  for (let v = Math.ceil(y0 / yStep - 1e-9) * yStep; v <= y1 + 1e-9; v += yStep) yticks.push(+v.toFixed(2));

  const byId = (id: string) => placed.find((p) => p.m.id === id);
  const copy = MODE_COPY[mode];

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
        right={
          <div className="flex flex-wrap items-center gap-2">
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
        }
      />

      <div className="card relative p-3 sm:p-6">
        <div ref={scroller} className="-mx-3 overflow-x-auto px-3 sm:mx-0 sm:px-0">
          <div className="relative min-w-[640px]">
            <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={`Pareto scatter: ${copy.title}`}>
              <defs>
                <marker id="arrowhead" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M0,1 L9,5 L0,9 Z" fill={C.muted} />
                </marker>
              </defs>
              <g transform={`translate(${M.l},${M.t})`}>
                <g className="chart-axis">
                  {xticks.map((t) => (
                    <g key={`x${t}`}>
                      <line className="chart-grid" x1={sx(t)} x2={sx(t)} y1={0} y2={IH} strokeDasharray="2 4" />
                      <text x={sx(t)} y={IH + 18} textAnchor="middle">
                        {isEff ? `${t}B` : t.toFixed(2)}
                      </text>
                    </g>
                  ))}
                  {yticks.map((t) => (
                    <g key={`y${t}`}>
                      <line className="chart-grid" x1={0} x2={IW} y1={sy(t)} y2={sy(t)} strokeDasharray="2 4" />
                      <text x={-10} y={sy(t) + 3.5} textAnchor="end">
                        {t.toFixed(2)}
                      </text>
                    </g>
                  ))}
                  <line x1={0} x2={IW} y1={IH} y2={IH} stroke={C.line} />
                  <line x1={0} x2={0} y1={0} y2={IH} stroke={C.line} />
                </g>
                <text x={IW / 2} y={IH + 44} textAnchor="middle" className="fill-muted font-sans text-[12px]">
                  {copy.xLabel}
                </text>
                <text transform={`translate(${-48},${IH / 2}) rotate(-90)`} textAnchor="middle" className="fill-muted font-sans text-[12px]">
                  {copy.yLabel}
                </text>

                {envelope && <path d={envelope} fill={C.o9} opacity={0.045} />}
                {frontPath && (
                  <path d={frontPath} fill="none" stroke={C.ink} strokeWidth={1.4} strokeOpacity={0.55} strokeLinejoin="round" />
                )}

                {ARROWS.map(([a, b]) => {
                  const pa = byId(a);
                  const pb = byId(b);
                  if (!pa || !pb) return null;
                  const dx = pb.x - pa.x;
                  const dy = pb.y - pa.y;
                  const len = Math.hypot(dx, dy) || 1;
                  if (len < pa.r + pb.r + 6) return null;
                  const ux = dx / len;
                  const uy = dy / len;
                  return (
                    <line
                      key={a + b}
                      x1={pa.x + ux * (pa.r + 3)}
                      y1={pa.y + uy * (pa.r + 3)}
                      x2={pb.x - ux * (pb.r + 4)}
                      y2={pb.y - uy * (pb.r + 4)}
                      stroke={C.muted}
                      strokeWidth={1.3}
                      strokeDasharray="5 4"
                      markerEnd="url(#arrowhead)"
                    />
                  );
                })}

                {placed.map((p) => {
                  const col = colorFor(p.m);
                  const isFront = front.has(p.m.id);
                  const dim = hover && hover !== p.m.id;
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
                      style={{ opacity: dim ? 0.35 : 1, transition: 'opacity 150ms' }}
                    >
                      {isFront && <circle cx={p.x} cy={p.y} r={p.r + 4.5} fill="none" stroke={col} strokeOpacity={0.35} strokeWidth={1} />}
                      <circle
                        cx={p.x}
                        cy={p.y}
                        r={p.r}
                        fill={p.full ? col : C.card}
                        fillOpacity={p.full ? (p.m.is_osler || p.m.id === 'pplx-27B' ? 0.92 : 0.6) : 1}
                        stroke={col}
                        strokeWidth={p.full ? 1.5 : 1.6}
                        strokeDasharray={p.full ? undefined : '3 2'}
                      />
                      <text
                        x={p.lx}
                        y={p.ly}
                        textAnchor={p.anchor}
                        className={`font-mono text-[11px] ${p.m.is_osler ? 'font-semibold' : ''}`}
                        fill={p.m.is_osler || isFront ? C.ink : C.muted}
                      >
                        {p.m.id}
                      </text>
                    </g>
                  );
                })}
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
                  <span className="font-semibold text-ink">{hovered.m.id}</span>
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
            <svg width="22" height="10"><path d="M0,8 L11,8 L11,2 L22,2" stroke={C.ink} strokeOpacity={0.55} fill="none" strokeWidth="1.4" /></svg>
            {copy.frontLabel}
          </span>
          <span className="flex items-center gap-1.5">
            <svg width="24" height="10"><line x1="0" y1="5" x2="24" y2="5" stroke={C.muted} strokeDasharray="5 4" strokeWidth="1.3" /></svg>
            Zero-shot base → Osler (training gain)
          </span>
          {mode !== 'macro' && (
            <span className="flex items-center gap-1.5">
              <svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="none" stroke={C.muted} strokeDasharray="3 2" strokeWidth="1.5" /></svg>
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
