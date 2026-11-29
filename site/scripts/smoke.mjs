// SSR smoke test: renders every entry mode, tab, view, metric and filter state
// to catch runtime crashes on missing/NOT MEASURED cells that tsc cannot see.
import { createServer } from 'vite';
import React from 'react';
import { renderToString } from 'react-dom/server';

const server = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
const h = React.createElement;
let failures = 0;
const check = (name, el, mustContain = []) => {
  try {
    const html = renderToString(el).replace(/<!-- -->/g, '');
    const text = html.replace(/<[^>]+>/g, '');
    const missing = mustContain.filter((s) => !html.includes(s) && !text.includes(s));
    if (html.includes('NaN')) throw new Error('rendered NaN');
    if (missing.length) throw new Error(`missing: ${missing.join(', ')}`);
    console.log(`ok   ${name} (${html.length.toLocaleString()} chars)`);
  } catch (e) {
    failures++;
    console.error(`FAIL ${name}: ${e.message}`);
  }
};
try {
  const App = (await server.ssrLoadModule('/src/App.tsx')).default;
  const { Leaderboard } = await server.ssrLoadModule('/src/components/Leaderboard.tsx');
  const { Pareto, __paretoTest } = await server.ssrLoadModule('/src/components/Pareto.tsx');
  const { Analytics, __test } = await server.ssrLoadModule('/src/components/Analytics.tsx');
  const { Explorer } = await server.ssrLoadModule('/src/components/Explorer.tsx');
  const { data } = await server.ssrLoadModule('/src/lib/data.ts');

  check('App full', h(App, { mode: 'full' }), ['0.7801', '0.8375', '98.2%', '33.7 ms / 17.3 GB', '0.0229', '0.8269', '26.5 ms', '2.7×', '3.1×']);
  check('App leaderboard', h(App, { mode: 'leaderboard' }), ['Full site', 'Pareto', 'Leaderboard', 'Submit']);
  for (const mode of ['macro', 'general', 'tradeoff'])
    for (const size of ['all', 'le10', 'le4'])
      for (const partial of mode === 'macro' ? [false] : [false, true]) {
        const tag = `Pareto ${mode}/${size}${partial ? '/partial' : ''}`;
        check(tag, h(Pareto, { initialMode: mode, initialSize: size, initialPartial: partial }));
        // Geometry: no label may touch a marker, line, arrow, badge, leader or another label.
        const L = __paretoTest.computeLayout(mode, size, partial);
        const hits = __paretoTest.layoutCollisions(L);
        const finite = (v) =>
          typeof v === 'number' ? Number.isFinite(v) : Array.isArray(v) ? v.every(finite) : v && typeof v === 'object' && !v.id ? Object.values(v).every(finite) : true;
        const nan =
          ![L.points.map((p) => [p.x, p.y, p.r]), L.labels.map((l) => l.box), L.arrows.map((a) => [a.a, a.b, a.c, a.badge]), L.xDomain, L.yDomain].every(finite) ||
          /NaN/.test(L.frontLine + L.area);
        if (hits.length || nan) {
          failures++;
          console.error(`FAIL ${tag} layout: ${nan ? 'NaN geometry; ' : ''}${hits.join('; ')}`);
        } else console.log(`ok   ${tag} layout (${L.labels.length} labels, ${L.arrows.length} arrows, 0 collisions)`);
      }
  // Derived annotation strings (computed from leaderboard.json, never typed in).
  check('Pareto macro annotations', h(Pareto, { initialMode: 'macro' }), ['+6.7 pts', '+5.2 pts', '0.780 · 17.3 GB', '0.753 · 9.6 GB', '0.760 · 52.9 GB', '← smaller / faster']);
  check('Pareto tradeoff annotations', h(Pareto, { initialMode: 'tradeoff' }), ['+15.5 pts', '+14.2 pts', 'Include partial-coverage models']);
  check('Pareto general models', h(Pareto, { initialMode: 'general' }), ['Osler-9B', 'elephant-1', 'pplx-27B', 'pplx-flash-v1.3', 'd1-2B']);
  for (const view of ['all', 'full', 'public'])
    for (const metric of ['accuracy', 'brier', 'ece', 'latency'])
      for (const size of ['all', 'le10', 'le4'])
        check(`Leaderboard ${view}/${metric}/${size}`, h(Leaderboard, { initial: { view, metric, size, extra: true } }));
  for (const m of data.models) check(`Detail ${m.id}`, h(Leaderboard, { initial: { open: m.id, extra: true } }));
  for (const t of ['calibration', 'selective', 'cardinality', 'privacy']) check(`Analytics ${t}`, h(Analytics, { initialTab: t }));
  for (const s of __test.REL_SETS) check(`Calibration ${s}`, h(__test.Calibration, { initialSet: s }));
  for (const s of __test.SEL_SETS) check(`Selective ${s}`, h(__test.Selective, { initialSet: s }));
  for (const s of __test.OPT_SETS) check(`OptionScaling ${s}`, h(__test.OptionScaling, { initialSet: s }));
  for (const e of data.clinical_examples) check(`Explorer ${e.id}`, h(Explorer, { initialId: e.id }), ['expected']);
  check('Selective mr_verdict callouts', h(__test.Selective, { initialSet: 'mr_verdict' }), ['98.2%', '99.8%']);
  check('Selective mimic callouts', h(__test.Selective, { initialSet: 'mimic_suite' }), ['90.3%']);
  check('Privacy numbers', h(Analytics, { initialTab: 'privacy' }), ['CLEAR', '+0.0468', '+0.0248', '0/300', 'lm_head']);
} finally {
  await server.close();
}
console.log(failures ? `\n${failures} FAILED` : '\nALL SMOKE CHECKS PASSED');
process.exit(failures ? 1 : 0);
