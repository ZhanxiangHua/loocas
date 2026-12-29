/* The opening animation of the project page: one forecast step of Loocas after the other.
   Every point is one of the 8,192 tokens (2 x 2 grid cells) and has the colour of the real humidity there, from the forecast in globe.js.
   The path of a token depends only on its number and the time, so the graphics card computes all of it. */
"use strict";

/* One step runs from 0 to 1. Tokens rest on the globe, rise, pass the entry block, run four laps, pass the exit block and land. */
const STEP = {rise: .09, entry: .23, ring: .30, exit: .74, fall: .81, land: .95, trail: .08};
const LAP = (STEP.exit - STEP.ring) / 4, TURN = 2 * Math.PI, RING_RADIUS = 1.78;
const GATES = [                                                    // place on the ring as a part of one turn
  {name: "Grid", at: .11, color: "#4fcf9a"}, {name: "Block A", at: .33, color: "#5aa2ff"}, {name: "Block B", at: .53, color: "#a58bff"},
  {name: "3 × 3", at: .7, color: "#8fa7b8", small: true}, {name: "Noise", at: .88, color: "#ff8d47", small: true}];
const GRID = .15;                                                    // half of the way around the gate on which a token is open as four cells
const PORTS = [{name: "Entry, A", short: "Entry", angle: -.75, height: -.57, color: "#5aa2ff", f: .258}, {name: "Exit, B", short: "Exit", angle: .75, height: .57, color: "#a58bff", f: .782}];

const TOKEN_VERTEX = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
in vec4 token; in vec4 chance;                                      // token: longitude, latitude, order, column+row*128; chance: random numbers
uniform sampler2D map; uniform float step_, spin, scale, ratio, ghost, calmness, lines; uniform vec2 centre, canvas, camera; uniform int frames, cell;
uniform vec3 palette[7];
out vec4 tint;
const float PI2 = 6.2831853;
float humidity(int frame){                                           // mean of the 2 x 2 grid cells of this token
  int n = int(token.w), x = (n%128)*2, y = (n/128)*2 + clamp(frame, 0, frames-1)*128; float sum = 0.;
  for(int j=0;j<2;j++) for(int i=0;i<2;i++) sum += texelFetch(map, ivec2(x+i, y+j), 0).r;
  return sum/4.;
}
vec3 paint(float v){ float k = clamp(v, 0., 1.)*6.; int i = int(min(floor(k), 5.)); return mix(palette[i], palette[i+1], k-float(i)); }
vec3 ring(float angle, float height, vec2 off){ return vec3(cos(angle)*(${RING_RADIUS}+off.x), height+off.y, sin(angle)*(${RING_RADIUS}+off.x)); }
vec3 turn(vec3 p){                                                   // camera: turn around the axis, then tilt
  float a = cos(camera.x), b = sin(camera.x), c = cos(camera.y), d = sin(camera.y);
  p = vec3(p.x*a+p.z*b, p.y, p.z*a-p.x*b); return vec3(p.x, p.y*c-p.z*d, p.y*d+p.z*c);
}
void main(){
  float lon = token.x+spin, c = cos(token.y); vec3 home = vec3(c*sin(lon), sin(token.y), c*cos(lon));
  float s = max(0., step_-${STEP.trail}*token.z), whole = floor(s), f = s-whole; int n = int(whole);
  float before = humidity(n), after = humidity(n+1);
  vec2 off = chance.xy; vec3 p = home; float flight = 0., flash = 0., web = 0., mixing = 0., open = 0.;
  if(f > ${STEP.rise} && f < ${STEP.land}){
    if(f < ${STEP.entry}){                                           // rise from the globe to the start of the ring
      float t = smoothstep(${STEP.rise}, ${STEP.entry}, f); vec3 goal = ring(-1.25, -.95, off), over = home*1.5+vec3(0., -.25, 0.);
      p = mix(mix(home, over, t), mix(over, goal, t), t); flight = t;
    } else if(f < ${STEP.ring}){ float t = (f-${STEP.entry})/${(STEP.ring - STEP.entry).toFixed(4)}; p = ring(-1.25*(1.-t), -.95*(1.-t), off); flight = 1.;
    } else if(f < ${STEP.exit}){                                     // four laps
      float lap = (f-${STEP.ring})/${LAP.toFixed(5)}, k = floor(lap), a = lap-k; flight = 1.;
      float since = a-${GATES[4].at}, size = k < .5 ? 1. : k < 1.5 ? .62 : k < 2.5 ? .43 : .12;       // measured size of the noise per pass
      if(since > 0.) flash = size*smoothstep(0., .03, since)*(1.-smoothstep(.04, .13, since));
      off += flash*(chance.zw-.5)*.75; open = 1.-smoothstep(.45, 1., abs(a-${GATES[0].at})/${GRID}); off = off*(1.+.35*open)+.021*open*(vec2(cell%2, cell/2)*2.-1.); p = ring(a*PI2, 0., off); mixing = (k+a)/4.;
      web = max(1.-abs(a-${GATES[1].at})/.09, 1.-abs(a-${GATES[2].at})/.09);
    } else if(f < ${STEP.fall}){ float t = (f-${STEP.exit})/${(STEP.fall - STEP.exit).toFixed(4)}; p = ring(1.25*t, .95*t, off); flight = 1.; mixing = 1.;
    } else { float t = smoothstep(${STEP.fall}, ${STEP.land}, f); vec3 goal = ring(1.25, .95, off), over = home*1.5+vec3(0., .25, 0.);
      p = mix(mix(goal, over, t), mix(over, home, t), t); flight = 1.-t; mixing = 1.; }
  } else if(f >= ${STEP.land}) mixing = 1.;
  if(ghost > .5){ p = home*.985; flight = 0.; }
  vec3 q = turn(p); float depth = 6.4-q.z; vec2 at = q.xy*6.4/depth;
  // points behind the globe are hidden: distance of the line of sight from the centre
  vec3 eye = vec3(0., 0., 6.4), ray = normalize(q-eye); float along = dot(-eye, ray), miss = length(eye+ray*along);
  float behind = length(q-eye) > along ? 1.-smoothstep(.96, 1.0, miss) : 0.;
  vec2 pixel = centre+at*scale; gl_Position = vec4(pixel/canvas*2.-1., 0., 1.);
  vec3 color = paint(mix(before, after, mixing)); color = mix(color, color*.6+vec3(.05, .2, .42), flight*.8); color = mix(color, vec3(1., .5, .2), min(1., flash*1.6)); color = mix(color, color*.55+vec3(.1, .42, .28), open*.75);
  float light = mix(.95*smoothstep(-.25, .75, q.z)+.05, .62, flight);
  float size = scale*ratio_(flight, c)*6.4/depth;
  size *= 1.-.42*open; gl_PointSize = max(size, 1.1*ratio);
  float alpha = light*(1.-behind)*(ghost > .5 ? .24 : 1.)*(cell > 0 ? open : 1.);
  if(lines > .5){ alpha = max(0., web)*.15*calmness; color = vec3(.55, .74, 1.); }
  tint = vec4(color*alpha, alpha*mix(1., .8, flight));
}`.replace("void main(){", "float ratio_(float flight, float c){ return mix(.046*max(.22, c), .012+.011*chance.z, flight); }\nvoid main(){");

const TOKEN_FRAGMENT = `#version 300 es
precision highp float; uniform float lines; in vec4 tint; out vec4 color;
void main(){ float a = lines > .5 ? 1. : 1.-smoothstep(.34, .5, length(gl_PointCoord-.5)); if(a <= 0.) discard; color = tint*a; }`;

class Machine {
  constructor(paint, draw, data) {
    this.paint = paint; this.draw = draw; this.data = data; this.step = 0; this.speed = 1 / 17; this.spin = 1.2; this.yaw = 0; this.pitch = .42; this.ready = false;
    this.total = data.leads.length - 1;                             // 17 calls of the network for 14 days
    const gl = this.gl = paint.getContext("webgl2", {alpha: true, premultipliedAlpha: true, antialias: true});
    if (!gl) return;
    const program = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, TOKEN_VERTEX], [gl.FRAGMENT_SHADER, TOKEN_FRAGMENT]]) {
      const shader = gl.createShader(kind); gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program); gl.useProgram(program); const places = {}; this.at = name => places[name] ??= gl.getUniformLocation(program, name);
    let seed = 7; const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;     // the same picture on every visit
    const values = [];
    for (let row = 0; row < 64; row++) for (let column = 0; column < 128; column++) {        // the tokens, north first
      const angle = random() * TURN, wide = .15 * Math.sqrt(random()), order = .75 * row / 63 + .25 * random();
      values.push((column + .25) * TURN / 128, (90 - (row + .5) * 180 / 64) * Math.PI / 180, order, row * 128 + column, wide * Math.cos(angle), wide * Math.sin(angle), random(), random());
    }
    const pairs = [];
    const near = i => { const row = Math.floor(i / 128), other = Math.min(63, Math.max(0, row + Math.round((random() - .5) * 14))); return other * 128 + Math.floor(random() * 128); };
    for (let i = 0; i < 1100; i++) { const a = Math.floor(random() * 8192); pairs.push(a, near(a)); }   // lines between tokens inside a block
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(values), gl.STATIC_DRAW);
    for (const [name, offset] of [["token", 0], ["chance", 16]]) { const a = gl.getAttribLocation(program, name); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 4, gl.FLOAT, false, 32, offset); }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(pairs), gl.STATIC_DRAW); this.pairs = pairs.length;
  }

  async load() {
    const gl = this.gl; if (!gl) return;
    const image = new Image(); image.src = this.data.maps.member.png; await image.decode();
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, image);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    this.ready = true;
  }

  resize() {
    const box = this.draw.getBoundingClientRect(), ratio = this.ratio = Math.min(devicePixelRatio || 1, 2); this.width = box.width; this.height = box.height;
    for (const canvas of [this.paint, this.draw]) { canvas.width = Math.round(box.width * ratio); canvas.height = Math.round(box.height * ratio); }
    const small = box.width <= 860;
    this.cx = box.width * (small ? .5 : .675); this.cy = small ? box.height * .27 : box.height * .44;
    this.scale = small ? Math.min(box.width / 4.7, box.height * .15) : Math.min(box.width * .136, box.height * .232);
  }

  /* Seconds pass: the first step is slow, then the loop picks up speed, and the last step is slow again. */
  advance(seconds) {
    const n = Math.floor(this.step), goal = n === 0 ? 1 / 17 : n === 1 ? 1 / 8 : n === 2 ? 1 / 4.5 : n === this.total - 1 ? 1 / 6 : 1 / 2.8;
    this.speed += (goal - this.speed) * (1 - Math.exp(-seconds * 1.6)); this.step = Math.min(this.total + STEP.trail, this.step + seconds * this.speed); this.spin += seconds * .05;
  }

  /* Screen position and depth of a point in space, as in the shader. */
  project(x, y, z) {
    const a = Math.cos(this.yaw), b = Math.sin(this.yaw), c = Math.cos(this.pitch), d = Math.sin(this.pitch), u = x * a + z * b, w = z * a - x * b, v = y * c - w * d, depth = y * d + w * c, k = 6.4 / (6.4 - depth) * this.scale;
    const hidden = depth < 0 && Math.hypot(u, v) * 6.4 / (6.4 - depth) < 1.01;
    return [this.cx + u * k, this.cy - v * k, hidden, k];
  }

  /* How strongly a gate shines at this moment: tokens pass it from time f to f + trail. */
  glow(times) { const f = this.step % 1; return Math.max(...times.map(t => { const x = (f - t) / STEP.trail; return x > -.15 && x < 1.25 ? Math.min(1, (x + .15) * 6, (1.25 - x) * 4) : 0; })); }

  render() {
    const {gl, ratio} = this;
    if (gl) {
      gl.viewport(0, 0, this.paint.width, this.paint.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      if (this.ready) {
        const at = this.at, set = (name, value) => gl.uniform1f(at(name), value); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        set("step_", this.step); set("spin", this.spin); set("scale", this.scale * ratio); set("ratio", ratio); set("calmness", Math.min(1, .09 / this.speed));
        gl.uniform2f(at("centre"), this.cx * ratio, (this.height - this.cy) * ratio); gl.uniform2f(at("canvas"), this.paint.width, this.paint.height);
        gl.uniform2f(at("camera"), this.yaw, this.pitch); gl.uniform1i(at("frames"), this.total + 1); gl.uniform3fv(at("palette"), PALETTES.flow.flatMap(rgb));
        gl.uniform1i(at("cell"), 0); set("lines", 0); set("ghost", 1); gl.drawArrays(gl.POINTS, 0, 8192);          // what stays behind on the globe
        set("ghost", 0); set("lines", 1); gl.drawElements(gl.LINES, this.pairs, gl.UNSIGNED_SHORT, 0);
        set("lines", 0);
        for (let cell = 0; cell < 4; cell++) { gl.uniform1i(at("cell"), cell); gl.drawArrays(gl.POINTS, 0, 8192); }      // the four cells of a token; three of them only show at the full-grid gate
      }
    }
    const g = this.draw.getContext("2d"); g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, this.width, this.height); g.lineCap = "round";
    const line = points => { g.beginPath(); let pen = false; for (const p of points) { const s = this.project(...p); if (s[2]) { pen = false; continue; } pen ? g.lineTo(s[0], s[1]) : g.moveTo(s[0], s[1]); pen = true; } g.stroke(); };
    g.strokeStyle = "rgba(143,178,210,.2)"; g.lineWidth = 1;
    for (const r of [RING_RADIUS - .2, RING_RADIUS + .2]) line(Array.from({length: 121}, (_, i) => [r * Math.cos(i * TURN / 120), 0, r * Math.sin(i * TURN / 120)]));
    const hoop = (angle, height, size, color, glow, name) => {      // a hoop around the stream, and its name
      const c = Math.cos(angle), s = Math.sin(angle);
      for (const [width, alpha] of [[9, .22 * glow], [2.2, .55 + .45 * glow]]) {
        g.strokeStyle = color; g.globalAlpha = alpha; g.lineWidth = width;
        line(Array.from({length: 49}, (_, i) => { const a = i * TURN / 48, r = RING_RADIUS + size * Math.cos(a); return [r * c, height + size * Math.sin(a), r * s]; }));
      }
      const middle = this.project(RING_RADIUS * c, height, RING_RADIUS * s), dx = middle[0] - this.cx, dy = middle[1] - this.cy, d = Math.hypot(dx, dy) || 1, away = size * middle[3] + 10;
      if (!middle[2]) {                                            // the name stands on the outer side of the hoop
        const small = this.width <= 860, x = small ? 0 : dx / d, y = small ? Math.sign(dy) : dy / d;      // on a phone above or below it
        g.globalAlpha = .8 + .2 * glow; g.fillStyle = color; g.textAlign = Math.abs(x) < .35 ? "center" : x > 0 ? "left" : "right"; g.textBaseline = "middle";
        g.font = `${size > .25 ? 680 : 600} ${small ? 12 : size > .25 ? 17 : 14}px Archivo, sans-serif`;
        const half = small ? g.measureText(name).width / 2 + 6 : 0, down = middle[1] + y * (away + (small ? 3 : 6));
        let across = middle[0] + x * away;
        if (small) {                                               // beside the globe, not on it
          const edge = Math.sqrt(Math.max(0, (1.05 * this.scale) ** 2 - (down - this.cy) ** 2)); if (edge) across = dx > 0 ? Math.max(across, this.cx + edge + half - 3) : Math.min(across, this.cx - edge - half + 3);
        }
        g.fillText(name, Math.max(half, Math.min(this.width - (small ? half : x > 0 ? g.measureText(name).width + 12 : 0), across)), down);
      }
      g.globalAlpha = 1;
    };
    for (const q of GATES) hoop(q.at * TURN, 0, q.small ? .2 : .29, q.color, this.glow([0, 1, 2, 3].map(k => STEP.ring + LAP * (k + q.at))), q.name);
    for (const q of PORTS) hoop(q.angle, q.height, .21, q.color, this.glow([q.f]), this.width <= 860 ? q.short : q.name);
  }

  /* Numbers for the text beside the animation. */
  state() {
    const middle = Math.max(0, this.step - STEP.trail / 2), call = Math.min(this.total - 1, Math.floor(middle)), f = middle >= this.total ? 1 : middle - call;
    const near = [0, 1, 2, 3, 4, 5].map(i => GATES[0].at + (i - 2.5) * .03);      // two convolutional blocks, three times in turn
    const passed = [PORTS[0].f, ...[0, 1, 2, 3].flatMap(k => [...near, GATES[1].at, GATES[2].at].map(a => STEP.ring + LAP * (k + a))), PORTS[1].f].filter(t => f > t).length;
    const part = f < STEP.rise ? 0 : f < STEP.ring ? 1 : f < STEP.exit ? 2 + Math.min(3, Math.floor((f - STEP.ring) / LAP)) : f < .88 ? 6 : 7;
    return {call, part, blocks: call * 34 + passed, hours: this.data.leads[f > .9 ? call + 1 : call], done: middle >= this.total};
  }
}
