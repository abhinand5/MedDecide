import type { ReactNode } from 'react';
import { ArrowRight, Database, FileText, Gauge, ShieldCheck, Trophy } from 'lucide-react';
import { data, derived, fmt, links, metric, pct } from '../lib/data';
import { C } from '../lib/colors';
import { HfIcon } from './Icons';

function Kpi({
  icon,
  value,
  label,
  sub,
}: {
  icon: ReactNode;
  value: ReactNode;
  label: string;
  sub: string;
}) {
  return (
    <div className="card group relative flex flex-col gap-3 p-5 transition hover:-translate-y-0.5 hover:shadow-[0_8px_30px_-12px_rgb(15_23_42/0.18)]">
      <div className="flex items-center justify-between text-muted">
        <span className="eyebrow">{label}</span>
        <span className="text-accent">{icon}</span>
      </div>
      <div className="num whitespace-nowrap text-[1.5rem] font-semibold leading-none tracking-tight text-ink">{value}</div>
      <p className="text-[13px] leading-snug text-muted">{sub}</p>
    </div>
  );
}

/** A real recorded output (clinical_examples[0]) rendered as the hero illustration. */
function DecisionCard() {
  const ex = data.clinical_examples[0];
  const q = ex?.questions.find((x) => x.type === 'choice') ?? ex?.questions[0];
  if (!ex || !q) return null;
  const opts = q.options ?? [];
  return (
    <div className="fade-up relative hidden lg:block">
      <div className="absolute -inset-3 -z-10 rounded-[28px] bg-accent/[0.06] blur-2xl" />
      <div className="card overflow-hidden shadow-[0_24px_60px_-30px_rgb(15_23_42/0.35)]">
        <div className="flex items-center justify-between border-b border-line px-5 py-3">
          <span className="font-mono text-[11px] text-muted">model.system_one(state, questions)</span>
          <span className="flex gap-1">
            <span className="h-2 w-2 rounded-full bg-line" />
            <span className="h-2 w-2 rounded-full bg-line" />
            <span className="h-2 w-2 rounded-full bg-line" />
          </span>
        </div>
        <div className="space-y-4 p-5">
          <div>
            <div className="eyebrow mb-1.5">state</div>
            <p className="line-clamp-3 font-mono text-[11.5px] leading-relaxed text-ink/80">{ex.state}</p>
          </div>
          <div>
            <div className="eyebrow mb-1.5">question · {q.type}</div>
            <p className="text-[13.5px] font-medium text-ink">{q.prompt}</p>
          </div>
          <div className="space-y-2.5">
            {opts.map((o) => (
              <div key={o.key}>
                <div className="mb-1 flex justify-between text-[12px]">
                  <span className={o.label === q.expected ? 'font-medium text-ink' : 'text-muted'}>{o.label}</span>
                  <span className="num text-ink">{o.p9b.toFixed(3)}</span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-subtle">
                  <div className="bar-grow h-full rounded-full" style={{ width: `${Math.max(o.p9b * 100, 0.8)}%`, background: C.o9 }} />
                </div>
              </div>
            ))}
          </div>
          <div className="flex items-center justify-between border-t border-line pt-3 font-mono text-[10.5px] text-muted">
            <span>Osler-9B · one prefill · Σp = 1</span>
            <a href="#examples" className="text-accent hover:underline">6 vignettes →</a>
          </div>
        </div>
      </div>
    </div>
  );
}

export function Hero() {
  const { o9, o4, p27, macroRank, macroRankedCount, panelEceRank, panelEceCount, speedup, vramRatio, freshRank, mr80, mr50 } = derived;
  const totalModels = 12;
  const ehrGain9 = o9?.ehr_docs_avg != null && p27?.ehr_docs_avg != null ? (o9.ehr_docs_avg - p27.ehr_docs_avg) * 100 : null;
  const ehrGain4 = o4?.ehr_docs_avg != null && p27?.ehr_docs_avg != null ? (o4.ehr_docs_avg - p27.ehr_docs_avg) * 100 : null;
  const fresh9 = o9 ? metric(o9, 'confirm_general', 'accuracy') : null;
  const panelEce9 = o9 ? metric(o9, 'panel', 'ece') : null;

  return (
    <section id="overview" className="relative overflow-hidden">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-[0.5] [background-image:linear-gradient(rgb(var(--line))_1px,transparent_1px),linear-gradient(90deg,rgb(var(--line))_1px,transparent_1px)] [background-size:56px_56px] [mask-image:radial-gradient(ellipse_70%_60%_at_50%_0%,black,transparent)]"
      />
      <div className="section relative pb-16 pt-14 sm:pt-20">
        <div className="fade-up inline-flex flex-wrap items-center gap-2 rounded-full border border-line bg-card px-3 py-1.5 font-mono text-[11px] text-muted">
          <span className="h-1.5 w-1.5 rounded-full bg-accent2" />
          Apache-2.0 · Standalone Merged Weights · Single-Pass Calibrated Probabilities
        </div>

        <div className="grid items-center gap-12 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <div>
        <h1 className="h-display fade-up mt-7 max-w-4xl text-[2.9rem] leading-[1.02] sm:text-[4.4rem]">
          Medical decisions,
          <br />
          <span className="italic text-accent">read once,</span> calibrated.
        </h1>
        <p className="fade-up mt-6 max-w-2xl text-[17px] leading-relaxed text-muted">
          <strong className="font-semibold text-ink">Osler-9B</strong> and <strong className="font-semibold text-ink">Osler-4B</strong> are open
          general medical &amp; clinical decision models returning calibrated probabilities across 2–255 options in a single prefill pass.
          Osler-9B ranks <span className="num text-ink">#{macroRank}</span> of {totalModels} overall,{' '}
          <span className="num text-ink">#{freshRank.rank}</span> on fresh post-cutoff decisions, and top-2 on Medical Exams &amp; External Panel —
          while both sizes beat a 27B decider on EHR &amp; clinical documentation
          {ehrGain9 !== null && (
            <>
              {' '}
              (<span className="num text-ink">+{ehrGain9.toFixed(1)} pts</span> for 9B
              {ehrGain4 !== null && (
                <>
                  , <span className="num text-ink">+{ehrGain4.toFixed(1)} pts</span> for 4B
                </>
              )}
              )
            </>
          )}
          .
        </p>

        <div className="fade-up mt-8 flex flex-wrap gap-2.5">
          <a href={links.arxiv} target="_blank" rel="noreferrer" className="btn-primary">
            <FileText size={15} /> Read Paper (arXiv)
          </a>
          <a href={links.hf_osler_9b} target="_blank" rel="noreferrer" className="btn-ghost">
            <HfIcon size={15} /> Osler-9B on HF
          </a>
          <a href={links.hf_osler_4b} target="_blank" rel="noreferrer" className="btn-ghost">
            <HfIcon size={15} /> Osler-4B on HF
          </a>
          <a href="#leaderboard" className="btn-ghost">
            Explore Leaderboard <ArrowRight size={15} />
          </a>
          <a href={links.hf_bench} target="_blank" rel="noreferrer" className="btn-ghost">
            <Database size={15} /> MedDecide-Bench
          </a>
        </div>
        </div>
        <DecisionCard />
        </div>

        <div className="mt-12 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <Kpi
            icon={<Trophy size={16} />}
            label="5-Set Macro · 9B"
            value={fmt(o9?.five_set_macro)}
            sub={`#${macroRank} of ${totalModels} overall (${macroRankedCount} full-suite); #${freshRank.rank} on Fresh Tier-2 (${fmt(fresh9)}) & top-3 on Exams & Panel.`}
          />
          <Kpi
            icon={<FileText size={16} />}
            label="EHR & Docs · 9B / 4B"
            value={fmt(o9?.ehr_docs_avg)}
            sub={
              ehrGain9 !== null && ehrGain4 !== null && p27?.ehr_docs_avg != null
                ? `+${ehrGain9.toFixed(1)} pts over pplx-27B (${fmt(p27.ehr_docs_avg)}); Osler-4B also leads 27B by +${ehrGain4.toFixed(1)} pts (${fmt(o4?.ehr_docs_avg)}).`
                : 'Mean accuracy across Clinical Docs & MIMIC EHR.'
            }
          />
          <Kpi
            icon={<ShieldCheck size={16} />}
            label="Abstention · Panel ECE"
            value={pct(mr80)}
            sub={`at 80% coverage (${pct(mr50)} at 50%) on Clinical Docs; #${panelEceRank} of ${panelEceCount} on External Panel ECE (${fmt(panelEce9)}).`}
          />
          <Kpi
            icon={<Gauge size={16} />}
            label="Speed & VRAM · 9B / 4B"
            value={
              <>
                {o9?.p50_ms_b1?.toFixed(1)}
                <span className="text-[0.95rem] font-medium text-muted"> ms</span>
                <span className="font-normal text-muted"> / </span>
                {o9?.peak_vram_gb?.toFixed(1)}
                <span className="text-[0.95rem] font-medium text-muted"> GB</span>
              </>
            }
            sub={`${speedup?.toFixed(1)}× faster & ${vramRatio?.toFixed(1)}× less VRAM than pplx-27B; Osler-4B runs in ${o4?.p50_ms_b1?.toFixed(1)} ms / ${o4?.peak_vram_gb?.toFixed(1)} GB (#3 overall).`}
          />
        </div>

        <div className="mt-4 grid gap-3 md:grid-cols-2">
          <div className="card flex items-start justify-between gap-4 px-5 py-4">
            <div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-accent">Osler-9B</span>
                <span className="badge bg-accent/10 text-accent">Flagship · Non-generative</span>
              </div>
              <p className="mt-1.5 text-[13px] leading-snug text-muted">
                8.39B · 17.3 GB VRAM · #1 overall (0.7801), #1 on Fresh Tier-2 &amp; EHR/Docs, top-3 on Medical Exams &amp; External Panel (2.2× faster than elephant-1). Native{' '}
                <code className="num text-ink">vllm-sr</code> serving; no <code className="num text-ink">lm_head</code>.
              </p>
            </div>
            <a href={links.hf_osler_9b} target="_blank" rel="noreferrer" className="shrink-0 font-mono text-[11.5px] text-accent hover:underline">
              HF →
            </a>
          </div>
          <div className="card flex items-start justify-between gap-4 px-5 py-4">
            <div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-ink">Osler-4B</span>
                <span className="badge bg-subtle text-ink">Compact · 9.6 GB VRAM</span>
              </div>
              <p className="mt-1.5 text-[13px] leading-snug text-muted">
                4.55B · 26.5 ms/item · #3 overall (0.7530, beating 8.95B elephant-1 at half the VRAM and within 0.7 pts of 27B). Beats 27B on Fresh Tier-2 &amp; EHR/Docs and
                dominates MedDecider-4B on all five headline sets.
              </p>
            </div>
            <a href={links.hf_osler_4b} target="_blank" rel="noreferrer" className="shrink-0 font-mono text-[11.5px] text-accent hover:underline">
              HF →
            </a>
          </div>
        </div>
      </div>
    </section>
  );
}
