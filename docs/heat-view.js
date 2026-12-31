/* The heatwaves of the project page: how many members saw the heat, for all 17 events together and one by one, and maps and members for the chosen event.
   The numbers come from heat.js, written by make_heat.py. Uses $, el and tip of index.html, PALETTES and rgb of globe-view.js. */
"use strict";

const heat = {day: 4, show: "mean", event: HEATWAVES.events.findIndex(e => e.name === "India")};   // days ahead, statistic of the maps, position in HEATWAVES.events
const HEAT_SHOW = {mean: ["Mean", "mean of 50 members"], p95: ["95th percentile", "95th percentile of 50 members"], max: ["Warmest member", "warmest of 50 members, cell by cell"]};
const HEAT_MODELS = [["Loocas", "loocas", "var(--s1)"], ["IFS-ENS", "ifs", "var(--s2)"]];
const degrees = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(1) + " °C", ahead = d => `${d} day${d > 1 ? "s" : ""} ahead`;
const eventYear = e => `${e.name} ${e.peak.slice(0, 4)}`;
const eventTime = e => new Date(e.peak + ":00Z").toLocaleDateString("en-GB", {day: "numeric", month: "long", year: "numeric", timeZone: "UTC"}) + `, ${e.peak.slice(11)} UTC`;

/* Position between the sorted values, as numpy.quantile does it. */
function quantile(sorted, q) { const at = q * (sorted.length - 1), i = Math.floor(at), j = Math.min(i + 1, sorted.length - 1); return sorted[i] + (at - i) * (sorted[j] - sorted[i]); }

/* Regional temperature: coldest, 5th percentile, mean, 95th percentile and warmest member, in °C. */
function members(event, model, day) {
  const v = event[model][day - 1];
  return {min: v[0] / 10, low: quantile(v, .05) / 10, mean: v.reduce((a, b) => a + b, 0) / v.length / 10, high: quantile(v, .95) / 10, max: v[v.length - 1] / 10};
}

/* One map in °C. The file has one byte per grid cell, and one map after the other for the ten starting days. */
function heatMap(event, name, day) {
  const bytes = atob(event.maps[name]), cells = event.lat.length * event.lon.length, first = bytes.length > cells ? (day - 1) * cells : 0;
  return Array.from({length: cells}, (_, i) => event.low + event.step * bytes.charCodeAt(first + i));
}

/* Paint one map: colours interpolated between the grid points, coasts and the box of the event. */
function paintHeat(canvas, event, values) {
  const ratio = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight, columns = event.lon.length, rows = event.lat.length, [low, high] = event.colours;
  if (!w) return;
  canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
  const g = canvas.getContext("2d"), W = canvas.width, H = canvas.height, image = g.createImageData(W, H), palette = PALETTES.heat.map(rgb);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {          // bilinear interpolation for every pixel
    const a = x / (W - 1) * (columns - 1), b = y / (H - 1) * (rows - 1), i = Math.min(columns - 2, Math.floor(a)), j = Math.min(rows - 2, Math.floor(b)), u = a - i, v = b - j, k = j * columns + i;
    const t = (values[k] * (1 - u) + values[k + 1] * u) * (1 - v) + (values[k + columns] * (1 - u) + values[k + columns + 1] * u) * v;
    const c = Math.max(0, Math.min(1, (t - low) / (high - low))) * 6, n = Math.min(5, Math.floor(c)), at = 4 * (y * W + x);
    for (let q = 0; q < 3; q++) image.data[at + q] = 255 * (palette[n][q] + (c - n) * (palette[n + 1][q] - palette[n][q]));
    image.data[at + 3] = 255;
  }
  g.putImageData(image, 0, 0); g.setTransform(ratio, 0, 0, ratio, 0, 0); g.lineJoin = "round";
  const west = event.lon[0], east = event.lon[columns - 1], north = event.lat[0], south = event.lat[rows - 1], X = lon => (lon - west) / (east - west) * w, Y = lat => (north - lat) / (north - south) * h;
  g.strokeStyle = "rgba(20,28,40,.8)"; g.lineWidth = 1; g.beginPath();
  for (const line of GLOBE.coast) for (let i = 0; i < line.length; i += 2) i ? g.lineTo(X(line[i] / 100), Y(line[i + 1] / 100)) : g.moveTo(X(line[0] / 100), Y(line[1] / 100));   // what lies outside is cut off
  const [bottom, top, left, right] = event.box;
  g.stroke(); g.setLineDash([5, 4]); g.lineWidth = 1.5; g.strokeRect(X(left), Y(top), X(right) - X(left), Y(bottom) - Y(top)); g.setLineDash([]);
}

/* A chart whose text keeps its size on a phone: returns the svg, whether the screen is small, and the width. */
function heatCanvas(id, wide, H) {
  const svg = $(id), small = innerWidth <= 860, W = small ? svg.parentNode.clientWidth || 360 : wide;
  svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  return [svg, small, W];
}

/* Share of members that saw the heat, as a mean over all events, from ten days to one day ahead. */
function heatShare() {
  const H = 400, [svg, , W] = heatCanvas("heat-share", 540, H), L = 46, R = 12, T = 14, B = 46, X = d => L + (W - L - R) * (10.5 - d) / 10, Y = v => T + (H - T - B) * (1 - v / 100), all = HEATWAVES.share;
  el(svg, "rect", {x: X(heat.day) - (W - L - R) / 20, y: T, width: (W - L - R) / 10, height: H - T - B, fill: "var(--ink)", opacity: .07});
  for (let v = 0; v <= 100; v += 25) { el(svg, "line", {x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--line)"}); el(svg, "text", {x: L - 8, y: Y(v) + 4, "text-anchor": "end"}, v + "%"); }
  for (const [kind, dash] of [["warm", ""], ["near", "7 4"]]) for (const [, m, color] of [...HEAT_MODELS].reverse()) {   // Loocas on top
    const points = all[kind][m].map((v, i) => [X(i + 1), Y(v)]);
    el(svg, "path", {d: "M" + points.map(p => p.map(q => q.toFixed(1)).join(" ")).join("L"), fill: "none", stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash, "stroke-linejoin": "round"});
    for (const [x, y] of points) el(svg, "circle", {cx: x, cy: y, r: 4.5, fill: dash ? "var(--surface)" : color, stroke: color, "stroke-width": 2});
  }
  el(svg, "text", {x: X(9.9), y: Y(60), class: "strong"}, "At most 1 °C colder"); el(svg, "text", {x: X(9.9), y: Y(1.5), class: "strong"}, "As warm as ERA5");
  for (let d = 1; d <= 10; d++) {                                     // labels, and an area to point at for every starting day
    el(svg, "text", {x: X(d), y: H - 24, "text-anchor": "middle", class: d === heat.day ? "strong" : ""}, d);
    const hit = el(svg, "rect", {x: X(d) - (W - L - R) / 20, y: T, width: (W - L - R) / 10, height: H - T, fill: "transparent", style: "cursor:pointer"});
    hit.onclick = () => { heat.day = d; drawHeat(); };
    hit.onpointermove = e => tip(e, `${ahead(d)}, mean of ${HEATWAVES.events.length} events\n` + HEAT_MODELS.map(([n, m]) => `${n}  at most 1 °C colder ${all.near[m][d - 1].toFixed(0)}%, as warm ${all.warm[m][d - 1].toFixed(0)}%`).join("\n"));
    hit.onpointerleave = () => tip();
  }
  el(svg, "text", {x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle"}, "Days ahead");
}

/* One row for every event: the share of members at most 1 °C colder than ERA5, for the chosen starting day. A click chooses the event. */
function heatEvents() {
  const H = 400, [svg, small, W] = heatCanvas("heat-events", 540, H), L = small ? 148 : 150, R = 14, T = 14, B = 46, slot = (H - T - B) / HEATWAVES.events.length, X = v => L + (W - L - R) * v / 100, d = heat.day - 1;
  for (let v = 0; v <= 100; v += 25) { el(svg, "line", {x1: X(v), x2: X(v), y1: T, y2: H - B, stroke: "var(--line)"}); el(svg, "text", {x: X(v), y: H - 24, "text-anchor": "middle"}, v + "%"); }
  HEATWAVES.events.forEach((event, i) => {
    const y = T + slot * (i + .5), [ours, ifs] = HEAT_MODELS.map(([, m]) => event.share.near[m][d]), chosen = i === heat.event, near = ours === ifs ? 3 : 0;
    if (chosen) el(svg, "rect", {x: 0, y: y - slot / 2, width: W, height: slot, fill: "var(--ink)", opacity: .1});
    el(svg, "text", {x: L - 12, y: y + 4, "text-anchor": "end", class: chosen ? "strong" : ""}, eventYear(event));
    el(svg, "line", {x1: X(ours), x2: X(ifs), y1: y, y2: y, stroke: "var(--ink2)", "stroke-width": 2, opacity: .45});
    el(svg, "circle", {cx: X(ifs) + near, cy: y, r: 5, fill: "var(--s2)"}); el(svg, "circle", {cx: X(ours) - near, cy: y, r: 5, fill: "var(--s1)"});   // equal values side by side
    const hit = el(svg, "rect", {x: 0, y: y - slot / 2, width: W, height: slot, fill: "transparent", style: "cursor:pointer"});
    hit.onclick = () => { heat.event = i; drawHeat(); };
    hit.onpointermove = e => tip(e, `${eventYear(event)}, ${ahead(heat.day)}\nLoocas  ${ours}%\nIFS-ENS  ${ifs}%`);
    hit.onpointerleave = () => tip();
  });
  el(svg, "text", {x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle"}, small ? "Members at most 1 °C colder" : "Members at most 1 °C colder than ERA5");
}

/* The regional temperature of the chosen event in all members, from every starting day. */
function heatChart() {
  const event = HEATWAVES.events[heat.event], H = 340, [svg, small, W] = heatCanvas("heat-chart", 900, H), L = small ? 42 : 52, R = 8, T = 14, B = 44, truth = event.era5 / 10, single = d => event.deterministic[d - 1] / 10, all = [truth];
  for (let d = 1; d <= 10; d++) for (const [, m] of HEAT_MODELS) { const s = members(event, m, d); all.push(s.min, s.max, single(d)); }
  const lowest = Math.min(...all), highest = Math.max(...all), step = highest - lowest > 30 ? 10 : highest - lowest > 12 ? 5 : 2, low = Math.floor(lowest / step) * step, high = Math.ceil(highest / step) * step;
  const slot = (W - L - R) / 10, X = d => L + slot * (10.5 - d), Y = v => T + (H - T - B) * (high - v) / (high - low), bar = small ? 5 : 9, gap = small ? 8 : 20, number = v => String(v).replace("-", "−");
  el(svg, "rect", {x: X(heat.day) - slot / 2, y: T, width: slot, height: H - T - B, fill: "var(--ink)", opacity: .07});
  for (let v = low; v <= high; v += step) { el(svg, "line", {x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--line)"}); el(svg, "text", {x: L - 8, y: Y(v) + 4, "text-anchor": "end"}, number(v) + (v === high ? " °C" : "")); }
  el(svg, "line", {x1: L, x2: W - R, y1: Y(truth), y2: Y(truth), stroke: "var(--ink)", "stroke-width": 1.8, "stroke-dasharray": "6 4"});
  for (let d = 10; d >= 1; d--) {                                     // one group per starting day: Loocas, deterministic, IFS-ENS
    HEAT_MODELS.forEach(([, m, color], i) => {
      const s = members(event, m, d), x = X(d) + (i ? gap : -gap);
      el(svg, "line", {x1: x, x2: x, y1: Y(s.min), y2: Y(s.max), stroke: color, "stroke-width": 1.6});
      el(svg, "rect", {x: x - bar / 2, y: Y(s.high), width: bar, height: Math.max(2, Y(s.low) - Y(s.high)), rx: Math.min(4, bar / 2), fill: color});
      el(svg, "circle", {cx: x, cy: Y(s.mean), r: small ? 3 : 4.5, fill: "var(--surface)", stroke: color, "stroke-width": 2});
    });
    const y = Y(single(d)), r = small ? 4.5 : 6;
    el(svg, "path", {d: `M${X(d)} ${y - r}L${X(d) + r} ${y}L${X(d)} ${y + r}L${X(d) - r} ${y}Z`, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 1.5});
    el(svg, "text", {x: X(d), y: H - 24, "text-anchor": "middle", class: d === heat.day ? "strong" : ""}, d);
    const hit = el(svg, "rect", {x: X(d) - slot / 2, y: T, width: slot, height: H - T, fill: "transparent", style: "cursor:pointer"});
    hit.onclick = () => { heat.day = d; drawHeat(); };
    hit.onpointermove = e => tip(e, `${ahead(d)}, ${eventYear(event)}\nERA5  ${degrees(truth)}\nLoocas, deterministic  ${degrees(single(d))}\n` + HEAT_MODELS.map(([n, m]) => { const s = members(event, m, d); return `${n}  mean ${degrees(s.mean)}, 95th ${degrees(s.high)}, warmest ${degrees(s.max)}`; }).join("\n"));
    hit.onpointerleave = () => tip();
  }
  el(svg, "text", {x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle"}, "Days ahead");
  $("heat-table").innerHTML = "<table><tr><th>Days ahead, °C</th>" + Array.from({length: 10}, (_, i) => `<th>${10 - i}</th>`).join("") + "</tr>" +
    [["Loocas, deterministic", single], ...HEAT_MODELS.flatMap(([n, m]) => [["5th percentile", "low"], ["mean", "mean"], ["95th percentile", "high"], ["warmest member", "max"]].map(([t, k]) => [`${n}, ${t}`, d => members(event, m, d)[k]])), ["ERA5", () => truth]]
      .map(([n, f]) => `<tr><td>${n}</td>` + Array.from({length: 10}, (_, i) => `<td>${number(f(10 - i).toFixed(1))}</td>`).join("") + "</tr>").join("") + "</table>";
}

/* Both numbers of the summary as a table, for all events together and for each one. */
function heatSummary() {
  const d = heat.day - 1, row = (name, s) => `<tr><td>${name}</td>` + ["near", "warm"].map(k => HEAT_MODELS.map(([, m]) => `<td>${Math.round(s[k][m][d])}%</td>`).join("")).join("") + "</tr>";
  $("heat-summary").innerHTML = `<table><tr><th>Members, ${ahead(heat.day)}</th><th>Loocas, at most 1 °C colder</th><th>IFS-ENS, at most 1 °C colder</th><th>Loocas, as warm</th><th>IFS-ENS, as warm</th></tr>` + row("<b>All events</b>", HEATWAVES.share) + HEATWAVES.events.map(e => row(eventYear(e), e.share)).join("") + "</table>";
}

/* Everything after a change. */
function drawHeat() {
  const event = HEATWAVES.events[heat.event], d = heat.day, note = HEAT_SHOW[heat.show][1], key = {mean: "mean", p95: "high", max: "max"}[heat.show];
  $("heat-when").textContent = `Forecast made ${ahead(d)}`; $("heat-day").value = 11 - d; $("heat-day").setAttribute("aria-valuetext", ahead(d));
  $("heat-event").value = heat.event;
  document.querySelectorAll("#heat-show button").forEach(b => b.setAttribute("aria-pressed", b.dataset.show === heat.show));
  $("heat-title").textContent = `${event.name}, ${eventTime(event)}`;
  const maps = [["ERA5", "what happened", "era5", event.era5 / 10], ["Loocas, deterministic", "one forecast", "deterministic", event.deterministic[d - 1] / 10], ["Loocas, ensemble", note, `loocas_${heat.show}`, members(event, "loocas", d)[key]], ["IFS-ENS", note, `ifs_${heat.show}`, members(event, "ifs", d)[key]]];
  document.querySelectorAll("#heat-maps figure").forEach((f, i) => {   // title, colours and the regional temperature
    const [name, text, map, value] = maps[i], canvas = f.querySelector("canvas"); f.querySelector("figcaption").innerHTML = `${name}<small>${text}</small>`; paintHeat(canvas, event, heatMap(event, map, d));
    canvas.setAttribute("aria-label", `Map: ${name}, ${text}`); f.querySelector("p").innerHTML = `Region<br><b>${degrees(value)}</b>`;
  });
  $("heat-colors").style.background = `linear-gradient(90deg,${PALETTES.heat.join()})`; [$("heat-low").textContent, $("heat-high").textContent] = event.colours.map(v => `${v} °C`.replace("-", "−"));
  heatShare(); heatEvents(); heatSummary(); heatChart();
}

/* Build the controls once. */
function startHeat() {
  $("heat-maps").innerHTML = '<figure><figcaption></figcaption><canvas role="img"></canvas><p></p></figure>'.repeat(4);
  $("heat-show").innerHTML = Object.entries(HEAT_SHOW).map(([k, v]) => `<button class="pick" data-show="${k}">${v[0]}</button>`).join("");
  $("heat-event").innerHTML = HEATWAVES.events.map((e, i) => `<option value="${i}">${eventYear(e)}</option>`).join("");
  $("heat-show").onclick = e => { const k = e.target.dataset.show; if (k) { heat.show = k; drawHeat(); } };
  $("heat-event").onchange = e => { heat.event = +e.target.value; drawHeat(); };
  $("heat-day").oninput = e => { heat.day = 11 - e.target.value; drawHeat(); };
  let width = innerWidth; addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; drawHeat(); } });
  document.fonts?.ready.then(drawHeat); drawHeat();
}
