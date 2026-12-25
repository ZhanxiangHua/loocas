/* The globe of the project page. The idea of one globe that travels with the page is from "Globe Itinerary" by Erwin Lejeune
   (https://github.com/guilyx/v5); the code is our own. WebGL 2 paints the maps, a 2D canvas on top draws coasts, tracks and labels.
   The maps come from globe.js, written by make_globe.py. */
"use strict";

const VERTEX = `#version 300 es
in vec2 corner; void main(){ gl_Position = vec4(corner, 0., 1.); }`;

const FRAGMENT = `#version 300 es
precision highp float; precision highp int;
uniform sampler2D map; uniform vec2 centre; uniform float radius, mixing, shown; uniform vec2 view;   // view: longitude and latitude in radians
uniform ivec2 size; uniform ivec2 frame; uniform vec3 grid;                                           // grid: first longitude, top latitude, step
uniform vec3 palette[7]; uniform vec3 plain;
out vec4 color;
vec4 weights(float t){ float a=t*t, b=a*t; return vec4(-.5*b+a-.5*t, 1.5*b-2.5*a+1., -1.5*b+2.*a+.5*t, .5*b-.5*a); }   // Catmull-Rom
float value(vec2 p, int n){
  vec2 cell = floor(p); vec4 wx = weights(p.x-cell.x), wy = weights(p.y-cell.y); float sum = 0.;
  for(int j=0;j<4;j++) for(int i=0;i<4;i++){                      // the 16 grid points around p
    int x = (int(cell.x)+i-1+2*size.x)%size.x, y = clamp(int(cell.y)+j-1, 0, size.y-1);
    sum += wx[i]*wy[j]*texelFetch(map, ivec2(x, y+n*size.y), 0).r;
  }
  return clamp(sum, 0., 1.);
}
void main(){
  vec2 q = (gl_FragCoord.xy-centre)/radius; float r = length(q), edge = 1.5/radius;
  if(r > 1.+edge){ discard; }
  float z = sqrt(max(0., 1.-r*r)), s = sin(view.y), c = cos(view.y);
  float lat = asin(clamp(q.y*c+z*s, -1., 1.)), lon = view.x+atan(q.x, z*c-q.y*s);
  vec2 p = vec2(mod(degrees(lon)-grid.x, 360.), grid.y-degrees(lat))/grid.z;
  float v = value(p, frame.x); if(mixing > 0.) v = mix(v, value(p, frame.y), mixing);
  float k = v*6.; int i = int(min(floor(k), 5.));
  vec3 rgb = mix(plain, mix(palette[i], palette[i+1], k-float(i)), shown);
  rgb *= mix(.72, 1., smoothstep(0., .55, z));                    // darker towards the rim
  color = vec4(rgb, 1.)*smoothstep(1.+edge, 1.-edge, r);
}`;

const PALETTES = {
  humidity: ["#4f3219", "#94683a", "#d3b58a", "#f1ece0", "#a6cae8", "#3d86cb", "#0f3f80"],
  flow: ["#8a5a33", "#c08a55", "#e6c99c", "#f7f0dd", "#a9d3f5", "#5aa2f0", "#3c78e0"],                     // humidity again, brighter for a dark ground
  noise: ["#fdf3e8", "#fbdcbd", "#f7bd8b", "#ee9552", "#d96c22", "#a84509", "#5f2503"],
  heat: ["#27418c", "#4f86c6", "#a9d0e4", "#f4eed6", "#f3b562", "#d9552b", "#6e0f1f"],
  land: ["#c3d8e6", "#c8dae3", "#cfdcdd", "#dcdfd3", "#e6e3cd", "#ece7cf", "#efe9d2"],
};
const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
const RAD = Math.PI / 180;

class Globe {
  /* paint: canvas for WebGL, draw: canvas for lines. */
  constructor(paint, draw, data) {
    this.paint = paint; this.draw = draw; this.data = data;
    this.view = {lon: -60, lat: 20, zoom: 1}; this.layer = null; this.shown = 0; this.place = {x: .5, y: .5, r: .4};
    this.coast = data.coast.map(line => { const out = []; for (let i = 0; i < line.length; i += 2) out.push(this.point(line[i + 1] / 100, line[i] / 100)); return out; });
    const gl = this.gl = paint.getContext("webgl2", {alpha: true, premultipliedAlpha: true, antialias: false});
    if (!gl) return;                                              // without WebGL 2 the coasts and tracks still work
    const program = this.program = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(kind); gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program); gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const corner = gl.getAttribLocation(program, "corner"); gl.enableVertexAttribArray(corner); gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
    const places = {}; this.at = name => places[name] ??= gl.getUniformLocation(program, name);
    this.textures = {};
  }

  /* Load all maps; resolves when the globe can be painted. */
  async load() {
    const gl = this.gl;
    if (!gl) return;
    await Promise.all(Object.entries(this.data.maps).map(async ([name, map]) => {
      const image = new Image(); image.src = map.png; await image.decode();
      const texture = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, image);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
      this.textures[name] = texture;
    }));
  }

  point(lat, lon) { const c = Math.cos(lat * RAD); return [c * Math.cos(lon * RAD), c * Math.sin(lon * RAD), Math.sin(lat * RAD)]; }

  /* Screen position of a point on the unit sphere, or null on the far side. */
  project(p) {
    const a = this.view.lon * RAD, b = this.view.lat * RAD, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    const front = p[0] * ca + p[1] * sa;
    if (front * cb + p[2] * sb < 0) return null;
    return [this.cx + this.radius * (p[1] * ca - p[0] * sa), this.cy - this.radius * (p[2] * cb - front * sb)];
  }

  resize() {
    const ratio = Math.min(devicePixelRatio || 1, 2), box = this.draw.getBoundingClientRect();
    for (const canvas of [this.paint, this.draw]) { canvas.width = Math.round(box.width * ratio); canvas.height = Math.round(box.height * ratio); }
    this.ratio = ratio; this.width = box.width; this.height = box.height;
  }

  path(points) {                                                  // adds one line; it is interrupted on the far side
    const g = this.context; let pen = false;
    for (const p of points) { const s = p && this.project(p); if (s) { pen ? g.lineTo(s[0], s[1]) : g.moveTo(s[0], s[1]); } pen = !!s; }
  }

  render(marks) {
    const css = getComputedStyle(this.draw), ink = css.getPropertyValue("--ink").trim(), gl = this.gl;
    this.cx = this.place.x * this.width; this.cy = this.place.y * this.height; this.radius = this.place.r * this.view.zoom;
    if (gl) {
      gl.viewport(0, 0, this.paint.width, this.paint.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      const layer = this.layer, map = layer && this.data.maps[layer.map];
      if (map && this.textures[layer.map]) {
        const at = this.at, whole = Math.floor(layer.frame), next = Math.min(whole + 1, map.frames - 1);
        gl.bindTexture(gl.TEXTURE_2D, this.textures[layer.map]);
        gl.uniform2f(at("centre"), this.cx * this.ratio, (this.height - this.cy) * this.ratio); gl.uniform1f(at("radius"), this.radius * this.ratio);
        gl.uniform2f(at("view"), this.view.lon * RAD, this.view.lat * RAD); gl.uniform1f(at("mixing"), next > whole ? layer.frame - whole : 0);
        gl.uniform1f(at("shown"), this.shown); gl.uniform2i(at("size"), map.width, map.height); gl.uniform2i(at("frame"), whole, next);
        gl.uniform3f(at("grid"), map.lon0, map.top, map.step); gl.uniform3fv(at("palette"), PALETTES[layer.palette].flatMap(rgb));
        gl.uniform3fv(at("plain"), rgb("#1a2c3d"));
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
    }
    const g = this.context = this.draw.getContext("2d");
    g.setTransform(this.ratio, 0, 0, this.ratio, 0, 0); g.clearRect(0, 0, this.width, this.height); g.lineJoin = g.lineCap = "round";
    g.strokeStyle = "rgba(20,38,58,.16)"; g.lineWidth = 1; g.beginPath();
    for (let lon = 0; lon < 360; lon += 30) this.path(Array.from({length: 33}, (_, i) => this.point(-80 + 5 * i, lon)));       // meridians
    for (let lat = -60; lat <= 60; lat += 30) this.path(Array.from({length: 73}, (_, i) => this.point(lat, 5 * i)));            // parallels
    g.stroke();
    g.strokeStyle = this.layer && this.layer.map === "land" ? "rgba(20,38,58,.6)" : "rgba(20,28,40,.78)"; g.lineWidth = this.view.zoom > 1.5 ? 1.2 : .9; g.beginPath();
    for (const line of this.coast) this.path(line);
    g.stroke();
    g.strokeStyle = ink; g.lineWidth = 1.5; g.beginPath(); g.arc(this.cx, this.cy, this.radius, 0, 7); g.stroke();
    if (marks) marks(g, this);
  }
}
