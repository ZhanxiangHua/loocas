/* The heatwave of the project page: four maps for one starting day, and the forecasts for one place from every starting day.
   The numbers come from heat.js, written by make_heat.py. Uses $, el and tip of index.html, PALETTES and rgb of globe-view.js. */
"use strict";

const heat = {day: 7, show: "p95", place: 0};                        // days ahead, statistic of the maps, position in HEATWAVE.places
const HEAT_SHOW = {mean: ["Mean", "mean of 50 members"], p95: ["95th percentile", "95th percentile of 50 members"], max: ["Warmest member", "warmest of 50 members, cell by cell"], chance: [`Chance of ${HEATWAVE.hot} °C`, `share of members with ${HEATWAVE.hot} °C or more`]};
const HEAT_SCALE = {temperature: [5, 45, "heat"], chance: [0, 100, "noise"]}, HEAT_BOX = [39, 65, -136.75, -105.75];
const HEAT_VIEW = {west: HEATWAVE.lon[0], east: HEATWAVE.lon[HEATWAVE.lon.length - 1], north: HEATWAVE.lat[0], south: HEATWAVE.lat[HEATWAVE.lat.length - 1]};
const degrees = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(1) + " °C", signed = v => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(1) + " °C";

/* Position between the sorted values, as numpy.quantile does it. */
function quantile(sorted, q) { const at = q * (sorted.length - 1), i = Math.floor(at), j = Math.min(i + 1, sorted.length - 1); return sorted[i] + (at - i) * (sorted[j] - sorted[i]); }

/* Coldest, 5th percentile, mean, 95th percentile and warmest member, in °C. */
function members(model, day) {
  const v = HEATWAVE.places[heat.place][model][day - 1];
  return {min: v[0] / 10, low: quantile(v, .05) / 10, mean: v.reduce((a, b) => a + b, 0) / v.length / 10, high: quantile(v, .95) / 10, max: v[v.length - 1] / 10};
}

/* The four maps: title, note under it, and values. Without members, a chance is 0 or 100%. */
function heatMaps() {
  const chance = heat.show === "chance", d = heat.day - 1, plain = v => chance ? v.map(t => t >= 10 * HEATWAVE.hot ? 100 : 0) : v.map(t => t / 10), many = m => chance ? HEATWAVE[m].chance[d] : HEATWAVE[m][heat.show][d].map(t => t / 10);
  return [["ERA5", chance ? `where it reached ${HEATWAVE.hot} °C` : "what happened", plain(HEATWAVE.era5)], ["Loocas, deterministic", chance ? "yes or no, from one forecast" : "one forecast", plain(HEATWAVE.deterministic[d])],
    ["Loocas, ensemble", HEAT_SHOW[heat.show][1], many("loocas")], ["IFS-ENS", HEAT_SHOW[heat.show][1], many("ifs")]];
}

/* Paint one map: colours interpolated between the grid points, coasts, the box and the places. */
function paintHeat(canvas, values) {
  const ratio = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight, columns = HEATWAVE.lon.length, rows = HEATWAVE.lat.length, [low, high, name] = HEAT_SCALE[heat.show === "chance" ? "chance" : "temperature"];
  if (!w) return;
  canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
  const g = canvas.getContext("2d"), W = canvas.width, H = canvas.height, image = g.createImageData(W, H), palette = PALETTES[name].map(rgb);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {          // bilinear interpolation for every pixel
    const a = x / (W - 1) * (columns - 1), b = y / (H - 1) * (rows - 1), i = Math.min(columns - 2, Math.floor(a)), j = Math.min(rows - 2, Math.floor(b)), u = a - i, v = b - j, k = j * columns + i;
    const t = (values[k] * (1 - u) + values[k + 1] * u) * (1 - v) + (values[k + columns] * (1 - u) + values[k + columns + 1] * u) * v;
    const c = Math.max(0, Math.min(1, (t - low) / (high - low))) * 6, n = Math.min(5, Math.floor(c)), at = 4 * (y * W + x);
    for (let q = 0; q < 3; q++) image.data[at + q] = 255 * (palette[n][q] + (c - n) * (palette[n + 1][q] - palette[n][q]));
    image.data[at + 3] = 255;
  }
  g.putImageData(image, 0, 0); g.setTransform(ratio, 0, 0, ratio, 0, 0); g.lineJoin = "round";
  const X = lon => (lon - HEAT_VIEW.west) / (HEAT_VIEW.east - HEAT_VIEW.west) * w, Y = lat => (HEAT_VIEW.north - lat) / (HEAT_VIEW.north - HEAT_VIEW.south) * h;
  g.strokeStyle = "rgba(20,28,40,.8)"; g.lineWidth = 1; g.beginPath();
  for (const line of GLOBE.coast) for (let i = 0; i < line.length; i += 2) i ? g.lineTo(X(line[i] / 100), Y(line[i + 1] / 100)) : g.moveTo(X(line[0] / 100), Y(line[1] / 100));   // what lies outside is cut off
  g.stroke(); g.setLineDash([5, 4]); g.strokeRect(X(HEAT_BOX[2]), Y(HEAT_BOX[1]), X(HEAT_BOX[3]) - X(HEAT_BOX[2]), Y(HEAT_BOX[0]) - Y(HEAT_BOX[1])); g.setLineDash([]);
  g.font = "600 12px Archivo, sans-serif"; g.textBaseline = "middle";
  HEATWAVE.places.forEach((p, n) => {                                    // all places as dots, the chosen one with its name
    const x = X(p.lon), y = Y(p.lat), chosen = n === heat.place;
    g.beginPath(); g.arc(x, y, chosen ? 5.5 : 3.5, 0, 7); g.fillStyle = chosen ? "#14263a" : "#fff"; g.fill(); g.strokeStyle = chosen ? "#fff" : "#14263a"; g.lineWidth = chosen ? 2 : 1.5; g.stroke();
    if (chosen) { g.textAlign = "center"; g.lineWidth = 3.5; g.strokeStyle = "#fff"; g.strokeText(p.name, x, y - 15); g.fillStyle = "#14263a"; g.fillText(p.name, x, y - 15); }
  });
}

/* The forecasts for the chosen place from every starting day. */
function heatChart() {
  const svg = $("heat-chart"), small = innerWidth <= 860, W = small ? svg.parentNode.clientWidth || 360 : 900, H = 340, L = small ? 42 : 52, R = 8, T = 14, B = 44, place = HEATWAVE.places[heat.place], truth = HEATWAVE.era5[place.cell] / 10;
  svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const all = [truth]; for (let d = 1; d <= 10; d++) for (const m of ["loocas", "ifs"]) { const s = members(m, d); all.push(s.min, s.max, HEATWAVE.deterministic[d - 1][place.cell] / 10); }
  const low = Math.floor(Math.min(...all) / 5) * 5, high = Math.ceil(Math.max(...all) / 5) * 5, slot = (W - L - R) / 10, X = d => L + slot * (10.5 - d), Y = v => T + (H - T - B) * (high - v) / (high - low), bar = small ? 5 : 9, gap = small ? 8 : 20;
  el(svg, "rect", {x: X(heat.day) - slot / 2, y: T, width: slot, height: H - T - B, fill: "var(--ink)", opacity: .07});
  for (let v = low; v <= high; v += 5) { el(svg, "line", {x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--line)"}); el(svg, "text", {x: L - 8, y: Y(v) + 4, "text-anchor": "end"}, v === high ? `${v} °C` : v); }
  el(svg, "line", {x1: L, x2: W - R, y1: Y(truth), y2: Y(truth), stroke: "var(--ink)", "stroke-width": 1.8, "stroke-dasharray": "6 4"});
  for (let d = 10; d >= 1; d--) {                                     // one group per starting day: Loocas, deterministic, IFS-ENS
    for (const [m, x, color] of [["loocas", X(d) - gap, "var(--s1)"], ["ifs", X(d) + gap, "var(--s2)"]]) {
      const s = members(m, d);
      el(svg, "line", {x1: x, x2: x, y1: Y(s.min), y2: Y(s.max), stroke: color, "stroke-width": 1.6});
      el(svg, "rect", {x: x - bar / 2, y: Y(s.high), width: bar, height: Math.max(2, Y(s.low) - Y(s.high)), rx: Math.min(4, bar / 2), fill: color});
      el(svg, "circle", {cx: x, cy: Y(s.mean), r: small ? 3 : 4.5, fill: "var(--surface)", stroke: color, "stroke-width": 2});
    }
    const y = Y(HEATWAVE.deterministic[d - 1][place.cell] / 10), r = small ? 4.5 : 6;
    el(svg, "path", {d: `M${X(d)} ${y - r}L${X(d) + r} ${y}L${X(d)} ${y + r}L${X(d) - r} ${y}Z`, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 1.5});
    el(svg, "text", {x: X(d), y: H - 24, "text-anchor": "middle", class: d === heat.day ? "strong" : ""}, d);
    const hit = el(svg, "rect", {x: X(d) - slot / 2, y: T, width: slot, height: H - T, fill: "transparent", style: "cursor:pointer"});
    hit.onclick = () => { heat.day = d; drawHeat(); };
    hit.onpointermove = e => tip(e, `${d} day${d > 1 ? "s" : ""} ahead, ${place.name}\nERA5  ${degrees(truth)}\nLoocas, deterministic  ${degrees(HEATWAVE.deterministic[d - 1][place.cell] / 10)}\n` + [["Loocas", "loocas"], ["IFS-ENS", "ifs"]].map(([n, m]) => { const s = members(m, d); return `${n}  mean ${degrees(s.mean)}, 95th ${degrees(s.high)}, warmest ${degrees(s.max)}`; }).join("\n"));
    hit.onpointerleave = () => tip();
  }
  el(svg, "text", {x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle"}, "Days ahead");
  $("heat-table").innerHTML = "<table><tr><th>Days ahead, °C</th>" + Array.from({length: 10}, (_, i) => `<th>${10 - i}</th>`).join("") + "</tr>" +
    [["Loocas, deterministic", d => HEATWAVE.deterministic[d - 1][place.cell] / 10], ...[["Loocas", "loocas"], ["IFS-ENS", "ifs"]].flatMap(([n, m]) => [["5th percentile", "low"], ["mean", "mean"], ["95th percentile", "high"], ["warmest member", "max"]].map(([t, k]) => [`${n}, ${t}`, d => members(m, d)[k]])), ["ERA5", () => truth]]
      .map(([n, f]) => `<tr><td>${n}</td>` + Array.from({length: 10}, (_, i) => `<td>${f(10 - i).toFixed(1)}</td>`).join("") + "</tr>").join("") + "</table>";
}

/* Everything after a change. */
function drawHeat() {
  const maps = heatMaps(), place = HEATWAVE.places[heat.place], chance = heat.show === "chance", [low, high, name] = HEAT_SCALE[chance ? "chance" : "temperature"], days = `${heat.day} day${heat.day > 1 ? "s" : ""} ahead`;
  $("heat-when").textContent = `Forecast made ${days}`; $("heat-day").value = 11 - heat.day; $("heat-day").setAttribute("aria-valuetext", days);
  document.querySelectorAll("#heat-show button").forEach(b => b.setAttribute("aria-pressed", b.dataset.show === heat.show));
  document.querySelectorAll("#heat-places button").forEach((b, i) => b.setAttribute("aria-pressed", i === heat.place));
  document.querySelectorAll("#heat-maps figure").forEach((f, i) => {   // title, colours and the value at the place
    const [title, note, values] = maps[i], v = values[place.cell]; f.querySelector("figcaption").innerHTML = `${title}<small>${note}</small>`; paintHeat(f.querySelector("canvas"), values);
    f.querySelector("canvas").setAttribute("aria-label", `Map: ${title}, ${note}`); f.querySelector("p").innerHTML = `${place.name}<br><b>${!chance ? degrees(v) : i > 1 ? Math.round(v) + "%" : v ? "yes" : "no"}</b>`;
  });
  $("heat-colors").style.background = `linear-gradient(90deg,${PALETTES[name].join()})`; $("heat-low").textContent = chance ? "0%" : `${low} °C`; $("heat-high").textContent = chance ? "100%" : `${high} °C`;
  $("heat-title").textContent = `${place.name}: forecasts from ten days to one day ahead`; heatChart();
  const cell = v => v === undefined ? "<td>–</td>" : `<td>${v}%</td>`, d = heat.day - 1;
  $("heat-land-title").textContent = `Did the forecast allow for this heat? The whole region, ${days}`;
  $("heat-land").innerHTML = "<tr><th></th><th>Mean error, °C</th><th>Land hotter than forecast or mean</th><th>Land hotter than 95th percentile</th><th>Land hotter than all members</th></tr>" +
    [["Loocas, deterministic", "deterministic"], ["Loocas, ensemble", "loocas"], ["IFS-ENS", "ifs"]].map(([n, k]) => { const x = HEATWAVE.land[k]; return `<tr><td>${n}</td><td>${signed(x.error[d]).replace(" °C", "")}</td>${cell(x.mean[d])}${cell(x.p95 && x.p95[d])}${cell(x.max && x.max[d])}</tr>`; }).join("");
}

/* Build the controls once. */
function startHeat() {
  $("heat-maps").innerHTML = '<figure><figcaption></figcaption><canvas role="img"></canvas><p></p></figure>'.repeat(4);
  $("heat-show").innerHTML = Object.entries(HEAT_SHOW).map(([k, v]) => `<button class="pick" data-show="${k}">${v[0]}</button>`).join("");
  $("heat-places").innerHTML = HEATWAVE.places.map((p, i) => `<button class="pick" data-place="${i}">${p.name}</button>`).join("");
  $("heat-show").onclick = e => { const k = e.target.dataset.show; if (k) { heat.show = k; drawHeat(); } };
  $("heat-places").onclick = e => { const k = e.target.dataset.place; if (k) { heat.place = +k; drawHeat(); } };
  $("heat-day").oninput = e => { heat.day = 11 - e.target.value; drawHeat(); };
  document.querySelectorAll("#heat-maps canvas").forEach(c => c.onclick = e => {   // the nearest place within a finger's width
    const box = c.getBoundingClientRect(), far = HEATWAVE.places.map(p => Math.hypot((p.lon - HEAT_VIEW.west) / (HEAT_VIEW.east - HEAT_VIEW.west) * box.width - e.clientX + box.left, (HEAT_VIEW.north - p.lat) / (HEAT_VIEW.north - HEAT_VIEW.south) * box.height - e.clientY + box.top)), k = far.indexOf(Math.min(...far));
    if (far[k] < 28) { heat.place = k; drawHeat(); }
  });
  let width = innerWidth; addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; drawHeat(); } });
  document.fonts?.ready.then(drawHeat); drawHeat();
}
