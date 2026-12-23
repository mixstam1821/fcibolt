"""The map viewer: one static page (Leaflet + OpenStreetMap from public CDNs) that reads
``latest.json`` and shows the latest probability map, the warning areas, the sites and their alert
state, with an animation of the last forecasts and a red banner when the service is stale."""

INDEX_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>fcibolt ⚡ lightning in the next hour</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html,body{margin:0;height:100%;font-family:system-ui,sans-serif}
#map{position:absolute;top:0;bottom:0;left:0;right:0}
.panel{position:absolute;z-index:1000;background:rgba(255,255,255,.94);border-radius:8px;padding:10px 12px;box-shadow:0 1px 6px rgba(0,0,0,.25);font-size:13px}
#info{top:10px;right:10px;max-width:330px}
#ctrl{bottom:22px;left:50%;transform:translateX(-50%);display:flex;gap:10px;align-items:center}
#banner{top:10px;left:50%;transform:translateX(-50%);background:#cf222e;color:#fff;display:none;font-weight:600}
.legend{height:10px;width:200px;background:linear-gradient(90deg,rgba(13,8,135,.2),#7e03a8,#cc4778,#f89540,#f0f921)}
.site-warning{color:#cf222e;font-weight:600}.site-clear{color:#1a7f37}
</style></head><body>
<div id="map"></div>
<div id="banner" class="panel">⚠ service stale: no new forecast for <span id="age"></span> min</div>
<div id="info" class="panel">
  <b>⚡ Probability of lightning in the next 60 min</b><br>
  <span id="when">loading…</span><br>
  <div class="legend"></div><div style="display:flex;justify-content:space-between;width:200px"><span>5%</span><span>30%+</span></div>
  <div id="stats"></div><div id="sites"></div>
  <div style="margin-top:6px"><a href="monitor.html">monitor</a> · data © EUMETSAT · fcibolt</div>
</div>
<div id="ctrl" class="panel"><button id="play">▶</button><input id="slider" type="range" min="0" max="0" value="0" style="width:260px"><span id="ft"></span></div>
<script>
const map = L.map('map', {zoomSnap: 0.25});
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 12, attribution: '© OpenStreetMap'}).addTo(map);
let idx = null, overlay = null, warn = null, siteLayer = L.layerGroup().addTo(map), k = 0, timer = null, fitted = false;
const fmt = s => s ? s.slice(0, 10) + ' ' + s.slice(11, 16) : '';
async function show(i) {
  if (!idx || !idx.frames.length) return;
  k = Math.max(0, Math.min(i, idx.frames.length - 1));
  const f = idx.frames[k];
  document.getElementById('slider').value = k;
  document.getElementById('ft').textContent = fmt(f.time) + ' UTC';
  if (overlay) map.removeLayer(overlay);
  overlay = L.imageOverlay(f.png + '?v=' + f.tag, idx.bounds, {opacity: 1}).addTo(map);
  if (warn) map.removeLayer(warn);
  try {
    const g = await (await fetch(f.geojson + '?v=' + f.tag)).json();
    warn = L.geoJSON(g, {style: {color: '#00e5ff', weight: 2, fill: false},
      onEachFeature: (ft, l) => l.bindPopup(`max P ${(ft.properties.max_probability*100).toFixed(0)}% · ${ft.properties.area_km2} km²<br>valid ${fmt(ft.properties.valid_from)}–${fmt(ft.properties.valid_to)} UTC`)}).addTo(map);
  } catch (e) {}
  document.getElementById('when').innerHTML = `from the ${fmt(f.time)} UTC scan, valid <b>${fmt(f.valid_from)}–${fmt(f.valid_to)} UTC</b>`;
  document.getElementById('stats').innerHTML = `max ${(f.max_probability*100).toFixed(0)}% · ${f.warnings} warning area(s), ${f.warning_area_km2} km² (≥ ${(f.threshold*100).toFixed(0)}%)`;
}
function sites() {
  siteLayer.clearLayers();
  const lines = (idx.sites || []).map(s => {
    const st = s.state || 'clear', col = st === 'warning' ? '#cf222e' : '#1a7f37';
    L.circle([s.lat, s.lon], {radius: s.radius_km * 1000, color: col, weight: 2, fillOpacity: 0.05}).addTo(siteLayer)
      .bindPopup(`<b>${s.name}</b><br>${st} · P ${((s.probability||0)*100).toFixed(0)}%` + (s.observed_flashes ? ` · ${s.observed_flashes} flashes observed` : ''));
    return `<div class="site-${st}">${st === 'warning' ? '⚡' : '✓'} ${s.name}: ${((s.probability||0)*100).toFixed(0)}%</div>`;
  });
  document.getElementById('sites').innerHTML = lines.length ? '<hr>' + lines.join('') : '';
}
async function load() {
  try { idx = await (await fetch('latest.json?t=' + Date.now())).json(); } catch (e) { return; }
  if (!fitted && idx.bounds) { map.fitBounds(idx.bounds); fitted = true; }
  const sl = document.getElementById('slider'); sl.max = Math.max(0, idx.frames.length - 1);
  if (!timer) show(idx.frames.length - 1);
  sites();
  const st = idx.status || {}, b = document.getElementById('banner');
  const age = st.last_scan ? (Date.now() - Date.parse(st.last_scan)) / 60000 - 10 : null;
  if (age !== null && age > (idx.stale_minutes || 25)) { b.style.display = 'block'; document.getElementById('age').textContent = age.toFixed(0); }
  else b.style.display = 'none';
}
document.getElementById('slider').oninput = e => show(+e.target.value);
document.getElementById('play').onclick = () => {
  if (timer) { clearInterval(timer); timer = null; document.getElementById('play').textContent = '▶'; show(idx.frames.length - 1); return; }
  document.getElementById('play').textContent = '⏸';
  timer = setInterval(() => show((k + 1) % idx.frames.length), 700);
};
load(); setInterval(load, 60000);
</script></body></html>
"""
