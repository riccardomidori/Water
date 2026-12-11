"""Crea un HTML locale che simula l'ambiente 'dash' per provare la pagina del report."""

import json
import sys
from pathlib import Path

root = Path(r"C:\Users\HP\Documents\Midori\Water")
page = root / "output" / "report_page"
data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "output" / "report_test"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("harness.html")

datasets = {}
for f in data_dir.glob("*.json"):
    datasets[f.stem] = json.loads(f.read_text(encoding="utf-8"))["rows"]

stub = """
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
<style>
:root{--color-fg:#1f1e1d;--color-fg-muted:#6b6a68;--color-bg:#faf9f5;--color-panel:#fff;--color-border-line:#e5e3dc;
--color-ok:#2e7d32;--color-warn:#b26a00;--color-bad:#c62828;--font-anthropic-sans:system-ui,sans-serif;--font-anthropic-serif:Georgia,serif;
--cds-font-size-caption:12px;--cds-font-size-body:14px;--cds-font-size-heading:16px;--cds-font-size-title:22px;--cds-font-weight-medium:600;
--cds-gap-xs:4px;--cds-gap-sm:8px;--cds-gap-md:12px;--cds-gap-lg:20px;--cds-gap-xl:32px;--cds-pad-xs:4px;--cds-pad-sm:8px;--cds-pad-md:12px;--cds-pad-lg:16px;--cds-pad-xl:28px;--cds-radius:8px;
--cds-chart-muted:#c9c6bd;--cds-chart-status-critical:#d84315;--cds-chart-grid:#eeece6;--cds-chart-axis:#bdbab2;--cds-chart-reference:#7d7a72;
--cds-text-secondary:#6b6a68;--cds-surface-popover:#fff;--cds-border:#ddd;--cds-shadow-popover:0 4px 14px rgba(0,0,0,.12)}
body{background:var(--color-bg);margin:0;padding:24px}
</style>
<script>
window.__DATA = %DATA%;
window.__errors = [];
window.addEventListener('error', (e) => window.__errors.push(String(e.message)));
const calcs = {}, draws = {};
window.dash = {
  colors: ['#3b6fb6','#e08a2c','#5a9e6f','#9c5bb5','#c4554d','#3fa7a3','#b8a03a','#7a6c5d','#d97aa5','#6b8fd6'],
  calc(id, spec) { calcs[id] = spec; },
  data(id) {
    if (calcs[id]) { const s = calcs[id]; try { return {status:'ok', data: s.fn(...s.inputs.map((i) => dash.data(i).data))}; } catch (e) { window.__errors.push('calc '+id+': '+e.message); return {status:'error', data:null}; } }
    if (window.__DATA[id]) return {status:'ok', data: window.__DATA[id]};
    return {status:'missing', data: []};
  },
  draw(name, fn) { draws[name] = fn; },
  onData(fn) { fn(); }, params() { return {}; }, setParams() {}, setLink() {}, loader() {},
};
function runDraws() {
  for (const [name, fn] of Object.entries(draws)) {
    document.querySelectorAll(`[data-draw="${name}"]`).forEach((el) => { try { (typeof fn === 'function' ? fn : fn.update)(el); } catch (e) { window.__errors.push(name + ': ' + e.message); } });
  }
}
window.addEventListener('load', () => setTimeout(runDraws, 50));
</script>
"""
html = (page / "index.html").read_text(encoding="utf-8")
html = html.replace(
    '<script src="app.js"></script>', "<script>" + (page / "app.js").read_text(encoding="utf-8") + "</script>"
)
html = html.replace(
    '<script src="charts.js"></script>', "<script>" + (page / "charts.js").read_text(encoding="utf-8") + "</script>"
)
html = html.replace(
    '<script src="energy.js"></script>', "<script>" + (page / "energy.js").read_text(encoding="utf-8") + "</script>"
)
out.write_text(
    "<!doctype html><html><head><meta charset='utf-8'>"
    + stub.replace("%DATA%", json.dumps(datasets))
    + "</head><body><div id='dash-root'>"
    + html
    + "</div></body></html>",
    encoding="utf-8",
)
print(out)
