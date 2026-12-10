// Logica condivisa: etichette, colori, formati, calcoli di flotta, tabelle e schede.
window.MW = (() => {
  const USES = ['doccia', 'vasca', 'wc', 'bidet', 'rubinetto', 'rubinetto_prolungato', 'lavatrice', 'lavastoviglie',
    'irrigazione', 'perdita_wc', 'flusso_basso_continuo', 'altro'];
  const USE_LABEL = {
    doccia: 'Doccia', vasca: 'Vasca', wc: 'WC', bidet: 'Bidet', rubinetto: 'Rubinetto (breve)',
    rubinetto_prolungato: 'Rubinetto prolungato', lavatrice: 'Lavatrice', lavastoviglie: 'Lavastoviglie',
    irrigazione: 'Irrigazione', perdita_wc: 'Perdita cassetta WC', flusso_basso_continuo: 'Flusso continuo', altro: 'Altro',
  };
  const WASTE = ['perdita_wc', 'flusso_continuo', 'perdita_nascosta', 'doccia_extra', 'wc_extra', 'rubinetti_aeratore'];
  const WASTE_LABEL = {
    perdita_wc: 'Cassetta WC che perde', flusso_continuo: 'Flusso continuo', perdita_nascosta: 'Perdita sotto soglia',
    doccia_extra: 'Doccia oltre obiettivo', wc_extra: 'Scarichi oltre 6 l', rubinetti_aeratore: 'Rubinetti senza aeratore',
  };
  const UTENZA = { EWCA30196: 'DG', EWCA30197: 'L', EWCS30143: 'B' };
  const SEV = { critical: 'critico', warning: 'attenzione', info: 'info' };
  const TYPE_LABEL = {
    mnf_positive: 'Flusso minimo notturno > 0', mnf_change_point: 'Aumento del minimo notturno',
    no_zero_flow_window: 'Nessuna pausa di flusso', continuous_flow: 'Flusso continuo', burst: 'Portata anomala (rottura)',
    long_use: 'Uso molto lungo', low_flow_leak: 'Bassa portata prolungata', toilet_flapper_leak: 'Cassetta WC che perde',
    subthreshold_leak: 'Perdita sotto soglia', pressure_decay: 'Calo di pressione a valvola chiusa',
  };
  const n = () => (dash.colors || []).length || 1;
  const useColor = (u) => {
    const i = USES.indexOf(u);
    if (u === 'perdita_wc') return 'var(--cds-chart-status-critical)';
    if (u === 'flusso_basso_continuo') return 'var(--color-bad)';
    if (u === 'altro') return 'var(--cds-chart-muted)';
    return dash.colors[(i < 0 ? 0 : i) % n()];
  };
  const wasteColor = (w) => {
    if (w === 'perdita_wc') return 'var(--cds-chart-status-critical)';
    if (w === 'flusso_continuo') return 'var(--color-bad)';
    if (w === 'perdita_nascosta') return 'var(--color-warn)';
    return dash.colors[(WASTE.indexOf(w) - 3) % n()];
  };
  const devLabel = (d) => (UTENZA[d] ? `${d} · ${UTENZA[d]}` : d);
  const loc = d3.formatLocale({ decimal: ',', thousands: '\u202f', grouping: [3], currency: ['', ' €'] });
  const f0 = loc.format(',.0f');
  const f1 = loc.format(',.1f');
  const num = (v, d = 0) => (v == null || Number.isNaN(+v) ? '—' : (d ? f1 : f0)(+v));
  const pct = (v) => (v == null ? '—' : `${(+v).toFixed(1).replace('.', ',')}%`);
  const it = (s) => String(s).replace('.', ',');

  // tooltip dentro il contenitore del grafico (position: relative)
  function tip(el) {
    let t = el.querySelector(':scope > .tip');
    if (!t) { t = document.createElement('div'); t.className = 'tip'; t.hidden = true; el.appendChild(t); }
    return {
      show(ev, lines) {
        t.replaceChildren(...lines.map((l, i) => { const d = document.createElement('div'); if (i === 0) d.style.fontWeight = '600'; d.textContent = l; return d; }));
        t.hidden = false;
        const r = el.getBoundingClientRect();
        let x = ev.clientX - r.left + 12, y = ev.clientY - r.top + 12;
        const w = t.offsetWidth;
        if (x + w > r.width) x = Math.max(0, ev.clientX - r.left - w - 12);
        t.style.left = `${x}px`; t.style.top = `${y}px`;
      },
      hide() { t.hidden = true; },
    };
  }
  // stato di una o più fonti: 'ok' se tutte ok
  function ready(el, ids) {
    const st = ids.map((id) => dash.data(id));
    const bad = st.find((s) => s.status !== 'ok');
    if (!bad) { el.classList.remove('dash-skeleton'); return st.map((s) => s.data); }
    if (bad.status !== 'loading') el.classList.remove('dash-skeleton');
    if (bad.status === 'error') { el.textContent = 'Dati non disponibili: impossibile caricare questa fonte.'; return null; }
    if (!el.firstChild || el.textContent !== '—') el.textContent = '—';
    return null;
  }
  return { USES, USE_LABEL, WASTE, WASTE_LABEL, UTENZA, SEV, TYPE_LABEL, useColor, wasteColor, devLabel, num, pct, it, tip, ready };
})();

// ---------------------------------------------------------------- calcoli di flotta
dash.calc('kpi', {
  title: 'Indicatori della flotta',
  description: 'Somme e medie sulle abitazioni: volumi, perdite, spreco evitabile e risparmi annui.',
  inputs: ['households', 'waste'],
  fn: (households, waste) => {
    const sum = (rows, k) => rows.reduce((a, r) => a + (+r[k] || 0), 0);
    const nh = households.length;
    const lday = sum(households, 'l_day');
    const leak = sum(households, 'leak_l_day');
    const avoid = sum(households, 'avoidable_l_day');
    const r1 = (x) => Math.round(x * 10) / 10;
    return [{
      households: nh,
      days: Math.round(sum(households, 'days')),
      m3_total: Math.round(sum(households, 'volume_l') / 1000),
      l_day_avg: Math.round(lday / nh),
      leak_l_day_avg: r1(leak / nh),
      leak_pct: r1((100 * leak) / lday),
      avoidable_pct: r1((100 * (leak + avoid)) / lday),
      alerts_critical: sum(households, 'critical'),
      m3_year_saving: Math.round(sum(waste, 'm3_year')),
      eur_year: Math.round(sum(waste, 'eur_year')),
      kwh_year: Math.round(sum(waste, 'kwh_year')),
      co2_kg_year: Math.round(sum(waste, 'co2_kg_year')),
    }];
  },
});

dash.calc('fleet_enduse', {
  title: 'Consumo per uso della flotta',
  description: "Litri al giorno per uso nell'abitazione media (media dei litri/giorno delle case) e quota sul totale.",
  inputs: ['enduse'],
  fn: (enduse) => {
    const devices = new Set(enduse.map((r) => r.device_id)).size || 1;
    const by = d3.rollup(enduse, (v) => d3.sum(v, (r) => +r.l_day) / devices, (r) => r.end_use);
    const tot = d3.sum(by.values());
    return [...by].map(([end_use, l_day]) => ({ end_use, l_day: Math.round(l_day * 10) / 10, share_pct: Math.round((1000 * l_day) / tot) / 10 }))
      .sort((a, b) => b.l_day - a.l_day);
  },
});

// ---------------------------------------------------------------- numeri nel testo e nelle schede
[['k-houses', 'households', (v) => MW.num(v)], ['k-days', 'days', (v) => MW.num(v)], ['k-avoid', 'avoidable_pct', MW.pct],
  ['k-leak', 'leak_pct', MW.pct], ['k-m3', 'm3_total', (v) => MW.num(v)], ['k-lday', 'l_day_avg', (v) => MW.num(v)],
  ['k-leakl', 'leak_l_day_avg', (v) => MW.num(v, 1)], ['k-crit', 'alerts_critical', (v) => MW.num(v)],
  ['k-save', 'm3_year_saving', (v) => MW.num(v)], ['k-save2', 'm3_year_saving', (v) => MW.num(v)],
  ['k-eur', 'eur_year', (v) => `${MW.num(v)} €`], ['k-kwh', 'kwh_year', (v) => MW.num(v)], ['k-co2', 'co2_kg_year', (v) => MW.num(v)],
].forEach(([name, field, fmt]) => dash.draw(name, (el) => {
  const k = dash.data('kpi');
  if (k.status !== 'ok' || !k.data || !k.data.length) { if (k.status !== 'loading') el.classList.remove('dash-skeleton'); el.textContent = '—'; return; }
  el.classList.remove('dash-skeleton');
  el.textContent = fmt(k.data[0][field]);
}));

// ---------------------------------------------------------------- tabelle
dash.draw('tab-quality', (tb) => {
  const h = dash.data('households');
  if (h.status !== 'ok') { tb.replaceChildren(); return; }
  tb.replaceChildren(...[...h.data].sort((a, b) => d3.ascending(a.device_id, b.device_id)).map((r) => {
    const tr = document.createElement('tr');
    const cells = [
      [r.device_id], [r.utenza], [r.first_day], [r.last_day], [MW.num(r.days, 1), 'n'], [MW.num(r.samples), 'n'],
      [MW.pct(r.repaired_pct), 'n'], [MW.num(r.pressure_errors), 'n'], [r.pressure_mbar == null ? '—' : `${MW.it((r.pressure_mbar / 1000).toFixed(2))} bar`, 'n'],
    ];
    cells.forEach(([v, cls]) => { const td = document.createElement('td'); td.textContent = v ?? '—'; if (cls) td.className = cls; tr.appendChild(td); });
    return tr;
  }));
});

dash.draw('tab-alerts', (tb) => {
  const a = dash.data('alerts');
  if (a.status !== 'ok') { tb.replaceChildren(); return; }
  const order = { critical: 0, warning: 1, info: 2 };
  const rows = [...a.data].sort((x, y) => (order[x.severity] - order[y.severity]) || d3.ascending(x.start, y.start));
  tb.replaceChildren(...rows.map((r) => {
    const tr = document.createElement('tr');
    tr.dataset.key = [r.device_id, r.type, r.start].map(encodeURIComponent).join(',');
    const sev = document.createElement('td');
    const s = document.createElement('span'); s.className = `sev ${r.severity}`; s.textContent = MW.SEV[r.severity] || r.severity; sev.appendChild(s);
    tr.appendChild(sev);
    [[MW.devLabel(r.device_id)], [MW.TYPE_LABEL[r.type] || r.type], [String(r.start).slice(0, 16).replace('T', ' ')],
      [r.est_loss_l_day == null ? '—' : MW.num(r.est_loss_l_day, 1), 'n'], [r.evidence]].forEach(([v, cls]) => {
      const td = document.createElement('td'); td.textContent = v ?? '—'; if (cls) td.className = cls; tr.appendChild(td);
    });
    return tr;
  }));
});

// ---------------------------------------------------------------- legende
function legend(el, keys, label, color) {
  el.replaceChildren(...keys.map((k) => {
    const s = document.createElement('span'); const i = document.createElement('i'); i.style.background = color(k);
    s.append(i, label[k] || k); return s;
  }));
}
dash.draw('legend-enduse', (el) => {
  const e = dash.data('enduse');
  if (e.status !== 'ok') { el.replaceChildren(); return; }
  const present = new Set(e.data.map((r) => r.end_use));
  legend(el, MW.USES.filter((u) => present.has(u)), MW.USE_LABEL, MW.useColor);
});
dash.draw('legend-leaks', (el) => {
  const w = dash.data('waste');
  if (w.status !== 'ok') { el.replaceChildren(); return; }
  const present = new Set(w.data.filter((r) => r.is_leak && +r.l_day > 0).map((r) => r.item));
  legend(el, MW.WASTE.slice(0, 3).filter((u) => present.has(u)), MW.WASTE_LABEL, MW.wasteColor);
});
dash.draw('legend-waste', (el) => {
  const w = dash.data('waste');
  if (w.status !== 'ok') { el.replaceChildren(); return; }
  const present = new Set(w.data.map((r) => r.item));
  legend(el, MW.WASTE.filter((u) => present.has(u)), MW.WASTE_LABEL, MW.wasteColor);
});

// ---------------------------------------------------------------- schede abitazione
dash.draw('houses', (el) => {
  const st = MW.ready(el, ['households', 'recommendations']);
  if (!st) return;
  const [houses, recs] = st;
  const byDev = d3.group(recs, (r) => r.device_id);
  const sorted = [...houses].sort((a, b) => b.score - a.score);
  el.replaceChildren(...sorted.map((h) => {
    const card = document.createElement('div'); card.className = 'card house'; card.id = `casa-${h.device_id}`;
    const head = document.createElement('div'); head.style.display = 'flex'; head.style.justifyContent = 'space-between'; head.style.alignItems = 'baseline';
    const t = document.createElement('h4'); t.textContent = MW.devLabel(h.device_id);
    const sc = document.createElement('div'); sc.className = 'score'; sc.textContent = h.score;
    sc.dataset.source = 'households'; sc.dataset.field = 'score'; sc.dataset.where = `device_id=${encodeURIComponent(h.device_id)}`;
    sc.style.color = h.score >= 75 ? 'var(--color-ok)' : h.score >= 50 ? 'var(--color-warn)' : 'var(--color-bad)';
    head.append(t, sc); card.appendChild(head);
    const sub = document.createElement('div'); sub.className = 'muted';
    sub.textContent = `punteggio /100 · ${h.occupants ? `${h.occupants} occupanti` : 'occupanti non noti'} · ${MW.num(h.days, 1)} giorni`;
    card.appendChild(sub);
    const rows = [
      ['Consumo', `${MW.num(h.l_day)} l/giorno`, 'l_day'],
      ['Per persona', h.l_person_day == null ? '—' : `${MW.num(h.l_person_day)} l/giorno`, 'l_person_day'],
      ['Perdite', `${MW.num(h.leak_l_day, 1)} l/giorno`, 'leak_l_day'],
      ['Evitabile (perdite incluse)', MW.pct(h.avoidable_pct), 'avoidable_pct'],
      ['Doccia tipica', h.shower_min == null ? '—' : `${MW.it(h.shower_min.toFixed(1))} min · ${MW.it(h.shower_lpm.toFixed(1))} l/min`, 'shower_min'],
      ['Scarico WC tipico', h.toilet_l == null ? '—' : `${MW.it(h.toilet_l.toFixed(1))} l`, 'toilet_l'],
      ['Risparmio possibile', `${MW.num(h.saving_eur_year)} €/anno`, 'saving_eur_year'],
      ['Allarmi critici', MW.num(h.critical), 'critical'],
    ];
    rows.forEach(([k, v, f]) => {
      const r = document.createElement('div'); r.className = 'row';
      const a = document.createElement('span'); a.textContent = k;
      const b = document.createElement('span'); b.textContent = v;
      b.dataset.source = 'households'; b.dataset.field = f; b.dataset.where = `device_id=${encodeURIComponent(h.device_id)}`;
      r.append(a, b); card.appendChild(r);
    });
    const list = byDev.get(h.device_id) || [];
    if (list.length) {
      const ul = document.createElement('ul');
      list.forEach((r) => {
        const li = document.createElement('li');
        const p = document.createElement('span'); p.className = `prio ${r.priority}`; p.textContent = r.priority;
        const b = document.createElement('b'); b.textContent = r.title;
        const s = r.saving_eur_year ? ` (≈ ${MW.num(r.saving_m3_year, 1)} m³ e ${MW.num(r.saving_eur_year)} €/anno)` : '';
        li.append(p, b, document.createTextNode(`${s}. ${r.action}`));
        ul.appendChild(li);
      });
      card.appendChild(ul);
    } else {
      const p = document.createElement('p'); p.className = 'muted'; p.textContent = 'Nessuna azione prioritaria: consumi efficienti e nessuna perdita.';
      card.appendChild(p);
    }
    return card;
  }));
});
