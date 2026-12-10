// Grafici d3. Ogni grafico è un disegno: rifà il contenuto a ogni chiamata.
function svgFor(el, h) {
  el.querySelectorAll(':scope > svg').forEach((s) => s.remove());
  if (el.firstChild && el.firstChild.nodeType === 3) el.firstChild.remove();
  const w = Math.max(280, el.clientWidth || 600);
  const svg = d3.select(el).insert('svg', ':first-child').attr('viewBox', `0 0 ${w} ${h}`).attr('height', h).attr('role', 'img');
  el.style.minHeight = '0';
  return { svg, w };
}
function labelWidth(svg, labels) {
  const t = svg.append('text').attr('font-size', 11);
  let m = 0;
  labels.forEach((l) => { t.text(l); m = Math.max(m, t.node().getComputedTextLength()); });
  t.remove();
  return m;
}

// barre orizzontali impilate: rows = [{key, label, parts:[{k, v, tip:[...]}], total, totalLabel}]
function hStack(el, rows, colorOf, opts = {}) {
  const tip = MW.tip(el);
  const barH = 26, gap = 10, top = 6, bottom = 26;
  const h = top + rows.length * (barH + gap) + bottom;
  const { svg, w } = svgFor(el, h);
  svg.attr('aria-label', opts.aria || 'Grafico a barre');
  const left = Math.min(w * 0.38, labelWidth(svg, rows.map((r) => r.label)) + 12);
  const right = 70;
  const max = d3.max(rows, (r) => r.total) || 1;
  const x = d3.scaleLinear().domain([0, max]).nice().range([left, w - right]);
  svg.append('g').attr('class', 'grid').attr('transform', `translate(0,${top})`)
    .call(d3.axisTop(x).ticks(Math.max(2, Math.floor((w - left - right) / 90))).tickSize(-(h - top - bottom)).tickFormat(''))
    .call((g) => g.select('.domain').remove());
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - bottom})`)
    .call(d3.axisBottom(x).ticks(Math.max(2, Math.floor((w - left - right) / 90))).tickFormat((d) => `${MW.num(d)}${opts.unit || ''}`));
  rows.forEach((r, i) => {
    const y = top + i * (barH + gap);
    svg.append('text').attr('x', left - 8).attr('y', y + barH / 2).attr('dy', '0.35em').attr('text-anchor', 'end').text(r.label);
    let acc = 0;
    r.parts.forEach((p) => {
      if (!(p.v > 0)) return;
      svg.append('rect').attr('x', x(acc)).attr('y', y).attr('height', barH).attr('width', Math.max(0, x(acc + p.v) - x(acc)))
        .style('fill', colorOf(p.k))
        .on('mousemove', (ev) => tip.show(ev, p.tip)).on('mouseleave', () => tip.hide());
      acc += p.v;
    });
    svg.append('text').attr('x', x(r.total) + 6).attr('y', y + barH / 2).attr('dy', '0.35em').style('fill', 'var(--color-fg)').text(r.totalLabel);
  });
}

dash.draw('chart-enduse', (el) => {
  const st = MW.ready(el, ['enduse']);
  if (!st) return;
  const [rows] = st;
  const by = d3.group(rows, (r) => r.device_id);
  const data = [...by].map(([d, v]) => {
    const parts = MW.USES.map((u) => v.find((r) => r.end_use === u)).filter(Boolean).map((r) => ({
      k: r.end_use, v: +r.l_day,
      tip: [`${MW.devLabel(d)} · ${MW.USE_LABEL[r.end_use] || r.end_use}`, `${MW.num(r.l_day, 1)} l/giorno (${MW.pct(r.share_pct)})`,
        `${MW.num(r.uses_day, 1)} usi/giorno · mediana ${MW.num(r.median_volume_l, 1)} l, ${MW.num(r.median_duration_s)} s, ${MW.num(r.median_flow_lpm, 1)} l/min`],
    }));
    const total = d3.sum(parts, (p) => p.v);
    return { key: d, label: MW.devLabel(d), parts, total, totalLabel: `${MW.num(total)} l/g` };
  }).sort((a, b) => b.total - a.total);
  hStack(el, data, MW.useColor, { aria: "Litri al giorno per uso in ogni abitazione", unit: ' l' });
});

dash.draw('chart-share', (el) => {
  const st = MW.ready(el, ['fleet_enduse']);
  if (!st) return;
  const [rows] = st;
  const data = rows.filter((r) => r.share_pct >= 0.1).map((r) => ({
    key: r.end_use, label: MW.USE_LABEL[r.end_use] || r.end_use,
    parts: [{ k: r.end_use, v: +r.share_pct, tip: [MW.USE_LABEL[r.end_use] || r.end_use, `${MW.pct(r.share_pct)} del consumo`, `${MW.num(r.l_day, 1)} l/giorno nell'abitazione media`] }],
    total: +r.share_pct, totalLabel: MW.pct(r.share_pct),
  }));
  hStack(el, data, MW.useColor, { aria: 'Quota del consumo per uso nella flotta', unit: '%' });
});

dash.draw('chart-hourly', (el) => {
  const st = MW.ready(el, ['hourly']);
  if (!st) return;
  const [rows] = st;
  const tip = MW.tip(el);
  const h = 260, m = { t: 8, r: 8, b: 26, l: 34 };
  const { svg, w } = svgFor(el, h);
  svg.attr('aria-label', "Litri per ora del giorno e per uso nell'abitazione media");
  const uses = MW.USES.filter((u) => rows.some((r) => r.end_use === u));
  const wide = d3.range(24).map((hr) => {
    const o = { hour: hr };
    uses.forEach((u) => { o[u] = d3.sum(rows.filter((r) => +r.hour === hr && r.end_use === u), (r) => +r.l_day); });
    return o;
  });
  const series = d3.stack().keys(uses)(wide);
  const x = d3.scaleBand().domain(d3.range(24)).range([m.l, w - m.r]).padding(0.12);
  const y = d3.scaleLinear().domain([0, d3.max(series, (s) => d3.max(s, (d) => d[1])) || 1]).nice().range([h - m.b, m.t]);
  svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickSize(-(w - m.l - m.r)).tickFormat('')).call((g) => g.select('.domain').remove());
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickFormat((d) => MW.num(d)));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickValues(w < 500 ? [0, 6, 12, 18] : d3.range(0, 24, 2)).tickFormat((d) => `${d}h`));
  series.forEach((s) => {
    svg.append('g').selectAll('rect').data(s).join('rect')
      .attr('x', (d) => x(d.data.hour)).attr('width', x.bandwidth()).attr('y', (d) => y(d[1])).attr('height', (d) => Math.max(0, y(d[0]) - y(d[1])))
      .style('fill', MW.useColor(s.key))
      .on('mousemove', (ev, d) => tip.show(ev, [`${d.data.hour}:00–${d.data.hour + 1}:00`, `${MW.USE_LABEL[s.key]}: ${MW.num(d[1] - d[0], 1)} l/giorno`, `Totale ora: ${MW.num(d3.sum(uses, (u) => d.data[u]), 1)} l/giorno`]))
      .on('mouseleave', () => tip.hide());
  });
});

function lineChart(el, seriesList, opts) {
  const tip = MW.tip(el);
  const h = opts.height || 260, m = { t: 10, r: opts.right ?? 110, b: 26, l: 40 };
  const { svg, w } = svgFor(el, h);
  svg.attr('aria-label', opts.aria);
  const all = seriesList.flatMap((s) => s.points);
  const x = opts.x(all, [m.l, w - m.r]);
  const y = d3.scaleLinear().domain(opts.yDomain || [0, d3.max(all, (p) => p.y) || 1]).nice().range([h - m.b, m.t]);
  svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickSize(-(w - m.l - m.r)).tickFormat('')).call((g) => g.select('.domain').remove());
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickFormat(opts.yFormat || ((d) => MW.num(d))));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(opts.xAxis(x, w - m.l - m.r));
  (opts.refs || []).forEach((r) => {
    svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(r.y)).attr('y2', y(r.y)).style('stroke', r.color).attr('stroke-dasharray', '5 4').attr('stroke-width', 1.5);
    svg.append('text').attr('x', w - m.r + 6).attr('y', y(r.y)).attr('dy', '0.35em').text(r.label);
  });
  seriesList.forEach((s) => {
    const line = d3.line().defined((p) => p.y != null).x((p) => opts.xv(x, p)).y((p) => y(p.y));
    svg.append('path').datum(s.points).attr('d', line).attr('fill', 'none').style('stroke', s.color).attr('stroke-width', 2);
    svg.append('g').selectAll('circle').data(s.points.filter((p) => p.y != null)).join('circle')
      .attr('cx', (p) => opts.xv(x, p)).attr('cy', (p) => y(p.y)).attr('r', opts.dot ?? 3.5).style('fill', s.color)
      .on('mousemove', (ev, p) => tip.show(ev, [s.label, ...p.tip])).on('mouseleave', () => tip.hide());
    const last = s.points.filter((p) => p.y != null).at(-1);
    if (last && opts.endLabels !== false) svg.append('text').attr('x', opts.xv(x, last) + 6).attr('y', y(last.y)).attr('dy', '0.35em').style('fill', s.color).text(s.label);
  });
}

dash.draw('chart-monthly', (el) => {
  const st = MW.ready(el, ['monthly']);
  if (!st) return;
  const [rows] = st;
  const months = [...new Set(rows.map((r) => r.month))].sort();
  const devs = [...new Set(rows.map((r) => r.device_id))].sort();
  const series = devs.map((d, i) => ({
    label: MW.devLabel(d), color: dash.colors[i % dash.colors.length],
    points: months.map((mo) => {
      const r = rows.find((q) => q.device_id === d && q.month === mo);
      return { m: mo, y: r ? +r.l_day : null, tip: r ? [mo, `${MW.num(r.l_day)} l/giorno`, `${r.days} giorni completi`] : [] };
    }),
  }));
  lineChart(el, series, {
    aria: 'Consumo medio giornaliero per mese e abitazione', right: 120,
    x: (_, range) => d3.scalePoint().domain(months).range(range).padding(0.3),
    xv: (x, p) => x(p.m),
    xAxis: (x, width) => d3.axisBottom(x).tickValues(months.filter((_, i) => i % Math.ceil(months.length / Math.max(2, Math.floor(width / 60))) === 0)),
  });
});

dash.draw('chart-valid', (el) => {
  const st = MW.ready(el, ['validation']);
  if (!st) return;
  const [rows] = st;
  const data = [...rows].sort((a, b) => d3.ascending(a.utenza, b.utenza) || b.presenza_pct - a.presenza_pct).map((r) => ({
    key: `${r.device_id}-${r.classe}`, label: `${r.utenza} · ${MW.USE_LABEL[r.classe] || r.classe}`,
    parts: [{ k: r.classe, v: +r.presenza_pct, tip: [`Diario ${r.utenza} · ${MW.USE_LABEL[r.classe] || r.classe}`, `${MW.pct(r.presenza_pct)} delle annotazioni ritrovate`, `${r.annotazioni} annotazioni, tolleranza ±${r.tolleranza_min} min`] }],
    total: +r.presenza_pct, totalLabel: `${MW.pct(r.presenza_pct)} (n=${r.annotazioni})`,
  }));
  hStack(el, data, MW.useColor, { aria: 'Quota di annotazioni del diario ritrovate per classe', unit: '%' });
});

dash.draw('legend-sim', (el) => {
  const s = dash.data('simulation');
  if (s.status !== 'ok') { el.replaceChildren(); return; }
  const items = [['Diario cartaceo', dash.colors[3 % dash.colors.length]], ['Pulsante in app', dash.colors[0]], ['Regole fisiche (oggi)', 'var(--cds-chart-reference)'], ['Modello multi-casa', 'var(--color-ok)']];
  el.replaceChildren(...items.map(([l, c]) => { const s2 = document.createElement('span'); const i = document.createElement('i'); i.style.background = c; s2.append(i, l); return s2; }));
});

dash.draw('chart-sim', (el) => {
  const st = MW.ready(el, ['simulation']);
  if (!st) return;
  const [rows] = st;
  const sup = (stile) => rows.filter((r) => r.stile === stile && r.metodo === 'supervisionato').sort((a, b) => a.giorni_etichettati - b.giorni_etichettati)
    .map((r) => ({ d: +r.giorni_etichettati, y: +r.macro_f1, tip: [`${r.giorni_etichettati} giorni etichettati`, `macro-F1 ${MW.it((+r.macro_f1).toFixed(2))}`, `F1 doccia ${MW.it((+r.f1_doccia).toFixed(2))}`, `~${MW.num(r.etichette)} etichette`] }));
  const phys = d3.mean(rows.filter((r) => r.metodo === 'fisico'), (r) => +r.macro_f1);
  const multi = d3.mean(rows.filter((r) => r.metodo === 'multi_casa'), (r) => +r.macro_f1);
  const refs = [];
  if (phys != null) refs.push({ y: phys, label: `Regole ${MW.it(phys.toFixed(2))}`, color: 'var(--cds-chart-reference)' });
  if (multi != null) refs.push({ y: multi, label: `Multi-casa ${MW.it(multi.toFixed(2))}`, color: 'var(--color-ok)' });
  lineChart(el, [
    { label: 'Diario cartaceo', color: dash.colors[3 % dash.colors.length], points: sup('carta') },
    { label: 'Pulsante in app', color: dash.colors[0], points: sup('app') },
  ], {
    aria: 'Qualità della disaggregazione (macro-F1) al crescere dei giorni etichettati', right: 120, endLabels: false, refs,
    yDomain: [0, 1], yFormat: (d) => MW.it(d.toFixed(1)),
    x: (all, range) => d3.scaleLinear().domain([0, d3.max(all, (p) => p.d) || 1]).range(range),
    xv: (x, p) => x(p.d),
    xAxis: (x) => d3.axisBottom(x).ticks(6).tickFormat((d) => `${d} gg`),
  });
});

dash.draw('chart-leaks', (el) => {
  const st = MW.ready(el, ['waste', 'households']);
  if (!st) return;
  const [waste, houses] = st;
  const leakItems = ['perdita_wc', 'flusso_continuo', 'perdita_nascosta'];
  const data = houses.map((h) => {
    const parts = leakItems.map((k) => waste.find((r) => r.device_id === h.device_id && r.item === k)).filter(Boolean).map((r) => ({
      k: r.item, v: +r.l_day, tip: [`${MW.devLabel(h.device_id)} · ${MW.WASTE_LABEL[r.item]}`, `${MW.num(r.l_day, 1)} l/giorno · ${MW.num(r.m3_year, 1)} m³/anno`, `${MW.num(r.eur_year)} €/anno`],
    }));
    const total = d3.sum(parts, (p) => p.v);
    return { key: h.device_id, label: MW.devLabel(h.device_id), parts, total, totalLabel: `${MW.num(total, 1)} l/g · ${MW.pct(h.leak_pct)}` };
  }).sort((a, b) => b.total - a.total);
  hStack(el, data, MW.wasteColor, { aria: 'Litri al giorno persi in perdite per abitazione', unit: ' l' });
});

dash.draw('chart-waste', (el) => {
  const st = MW.ready(el, ['waste', 'households']);
  if (!st) return;
  const [waste, houses] = st;
  const data = houses.map((h) => {
    const parts = MW.WASTE.map((k) => waste.find((r) => r.device_id === h.device_id && r.item === k)).filter(Boolean).map((r) => ({
      k: r.item, v: +r.l_day,
      tip: [`${MW.devLabel(h.device_id)} · ${MW.WASTE_LABEL[r.item]}`, `${MW.num(r.l_day, 1)} l/giorno · ${MW.num(r.m3_year, 1)} m³/anno`,
        `${MW.num(r.eur_year)} €/anno${+r.kwh_year > 0 ? ` · ${MW.num(r.kwh_year)} kWh/anno` : ''}`],
    }));
    const total = d3.sum(parts, (p) => p.v);
    return { key: h.device_id, label: MW.devLabel(h.device_id), parts, total, totalLabel: `${MW.num(total)} l/g · ${MW.num(h.saving_eur_year)} €/a` };
  }).sort((a, b) => b.total - a.total);
  hStack(el, data, MW.wasteColor, { aria: 'Litri al giorno evitabili per voce in ogni abitazione', unit: ' l' });
});

dash.draw('chart-mnf', (el) => {
  const st = MW.ready(el, ['nights']);
  if (!st) return;
  const [rows] = st;
  const tip = MW.tip(el);
  const devs = [...new Set(rows.map((r) => r.device_id))].sort();
  const rowH = 20, gap = 6, top = 4, bottom = 24;
  const h = top + devs.length * (rowH + gap) + bottom;
  const { svg, w } = svgFor(el, h);
  svg.attr('aria-label', 'Calendario delle notti: flusso minimo notturno nullo (grigio) o positivo (rosso), per abitazione');
  const left = labelWidth(svg, devs.map((d) => MW.devLabel(d))) + 12;
  const day = (s) => new Date(`${String(s).slice(0, 10)}T00:00:00Z`);
  const ext = d3.extent(rows, (r) => day(r.night));
  const x = d3.scaleUtc().domain([ext[0], d3.utcDay.offset(ext[1], 1)]).range([left, w - 8]);
  const cw = Math.max(1, x(d3.utcDay.offset(ext[0], 1)) - x(ext[0]));
  const maxv = Math.max(0.05, d3.max(rows, (r) => +r.mnf_lpm || 0));
  const op = d3.scaleSqrt().domain([0, maxv]).range([0.35, 1]);
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - bottom})`)
    .call(d3.axisBottom(x).ticks(Math.max(2, Math.floor((w - left) / 90))).tickFormat(d3.utcFormat('%b %y')));
  devs.forEach((d, i) => {
    const y = top + i * (rowH + gap);
    svg.append('text').attr('x', left - 8).attr('y', y + rowH / 2).attr('dy', '0.35em').attr('text-anchor', 'end').text(MW.devLabel(d));
    svg.append('g').selectAll('rect').data(rows.filter((r) => r.device_id === d)).join('rect')
      .attr('x', (r) => x(day(r.night))).attr('y', y).attr('width', Math.max(1, cw - (cw > 3 ? 0.5 : 0))).attr('height', rowH)
      .style('fill', (r) => (+r.mnf_lpm > 0 ? 'var(--cds-chart-status-critical)' : 'var(--cds-chart-muted)'))
      .style('opacity', (r) => (+r.mnf_lpm > 0 ? op(+r.mnf_lpm) : 0.55))
      .on('mousemove', (ev, r) => tip.show(ev, [`${MW.devLabel(d)} · notte del ${d3.utcFormat('%d/%m/%Y')(day(r.night))}`,
        `minimo notturno ${MW.it((+r.mnf_lpm || 0).toFixed(3))} l/min${+r.mnf_lpm > 0 ? ` (≈ ${MW.num(+r.mnf_lpm * 1440)} l/giorno se costante)` : ''}`,
        `flusso nullo per il ${MW.num(100 * (+r.zero_flow_ratio || 0))}% della notte`]))
      .on('mouseleave', () => tip.hide());
  });
});
