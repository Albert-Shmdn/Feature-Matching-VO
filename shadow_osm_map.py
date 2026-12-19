"""
shadow_osm_map.py - draw a shadow run on an OpenStreetMap (interactive web page).

    python3 shadow_osm_map.py                      # newest run in shadow_logs/
    python3 shadow_osm_map.py shadow_logs/run_...  # a specific run

Writes <run>/osm_map.html. Copy that file to your PC and open it in a browser
(the browser needs internet to load the OpenStreetMap tiles; the Pi does not).

Lines:  blue = true GPS path,  red = VO only,  green = VO + satellite (fused).
Orange dots = individual satellite fixes (hover/click for the error).
Layer switch (top right): OpenStreetMap / satellite photo, and show/hide each line.
"""
import csv
import glob
import json
import os
import sys


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        run = args[0].rstrip("/")
    else:
        runs = sorted(glob.glob("shadow_logs/run_*"))
        if not runs:
            sys.exit("No runs found in shadow_logs/")
        run = runs[-1]
    tr = rows(os.path.join(run, "track.csv"))
    if len(tr) < 2:
        sys.exit("track.csv has too few rows - nothing to draw")
    gps = [[float(r["gps_lat"]), float(r["gps_lon"])] for r in tr]
    vo = [[float(r["vo_lat"]), float(r["vo_lon"])] for r in tr]
    fused = [[float(r["fused_lat"]), float(r["fused_lon"])] for r in tr]
    fixes, rejected = [], []
    fp = os.path.join(run, "satellite_fixes.csv")
    if os.path.exists(fp):
        for r in rows(fp):
            if r.get("accepted", "1") not in ("1", ""):
                rejected.append([float(r["sat_lat"]), float(r["sat_lon"]),
                                 f"REJECTED t={r['t_s']} s: {r.get('reason', '')} "
                                 f"(would be {r['err_m']} m off)"])
                continue
            fixes.append([float(r["sat_lat"]), float(r["sat_lon"]),
                          f"USED t={r['t_s']} s, {r.get('inliers', r['matches'])}/{r['matches']} "
                          f"agree, error {r['err_m']} m"])
    last = tr[-1]
    info = (f"{os.path.basename(run)}<br>"
            f"final error: VO {last['err_vo_m']} m, VO+satellite {last['err_fused_m']} m<br>"
            f"GPS distance flown: {last['gps_dist_m']} m, satellite fixes: {len(fixes)} used, {len(rejected)} rejected")
    data = json.dumps({"gps": gps, "vo": vo, "fused": fused, "fixes": fixes, "rejected": rejected, "info": info})
    html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Shadow run map</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}
.box{background:#fff;padding:8px 10px;border-radius:6px;font:13px sans-serif;box-shadow:0 1px 4px #0006}
.k{display:inline-block;width:22px;height:4px;vertical-align:middle;margin-right:6px}</style></head>
<body><div id="map"></div><script>
const D = __DATA__;
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom:19, attribution:'&copy; OpenStreetMap contributors'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:19, attribution:'Tiles &copy; Esri'});
const map = L.map('map', {layers:[osm]});
const g = L.polyline(D.gps, {color:'#1565c0', weight:4}).bindTooltip('True GPS path');
const v = L.polyline(D.vo, {color:'#d32f2f', weight:3}).bindTooltip('VO only');
const f = L.polyline(D.fused, {color:'#2e7d32', weight:4}).bindTooltip('VO + satellite');
const fx = L.layerGroup(D.fixes.map(p => L.circleMarker([p[0],p[1]],
  {radius:5, color:'#e65100', fillOpacity:0.9}).bindTooltip(p[2])));
const rj = L.layerGroup(D.rejected.map(p => L.circleMarker([p[0],p[1]],
  {radius:4, color:'#757575', fillOpacity:0.5}).bindTooltip(p[2])));
const st = L.layerGroup([
  L.circleMarker(D.gps[0], {radius:8, color:'#000', fillColor:'#fff', fillOpacity:1}).bindTooltip('Start'),
  L.circleMarker(D.gps[D.gps.length-1], {radius:8, color:'#000', fillColor:'#000', fillOpacity:1}).bindTooltip('End (GPS)'),
  L.circleMarker(D.fused[D.fused.length-1], {radius:8, color:'#2e7d32', fillColor:'#2e7d32', fillOpacity:1}).bindTooltip('End (VO+satellite)')]);
[g, f, v, fx, st].forEach(l => l.addTo(map));
L.control.layers({'OpenStreetMap': osm, 'Satellite photo': sat},
  {'True GPS path': g, 'VO + satellite': f, 'VO only': v, 'Satellite fixes used': fx, 'Rejected fixes (grey)': rj, 'Start / end': st}).addTo(map);
map.fitBounds(L.polyline(D.gps.concat(D.vo, D.fused)).getBounds().pad(0.1));
L.control.scale({imperial:false}).addTo(map);
const legend = L.control({position:'bottomleft'});
legend.onAdd = () => { const d = L.DomUtil.create('div','box');
  d.innerHTML = '<span class="k" style="background:#1565c0"></span>True GPS<br>' +
   '<span class="k" style="background:#2e7d32"></span>VO + satellite<br>' +
   '<span class="k" style="background:#d32f2f"></span>VO only<br>' +
   '<span class="k" style="background:#e65100;height:8px;border-radius:4px"></span>Satellite fix<br><hr>' + D.info;
  return d; };
legend.addTo(map);
</script></body></html>""".replace("__DATA__", data)
    out = os.path.join(run, "osm_map.html")
    with open(out, "w") as fh:
        fh.write(html)
    print(f"Wrote {out}\nCopy it to your PC and open it in a browser (needs internet for the map tiles).")


if __name__ == "__main__":
    main()
