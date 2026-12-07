/*!
 * hero-flow.js — hero animation: Gaussian noise -> continuous action chunks,
 * drawn the way an autoregressive normalizing flow (TARFlow / STARFlow) samples.
 *
 * The picture: x is time within the action chunk, y is the action value.
 * Every column is one token. Each curve is one sampled chunk.
 *   1. noise        every token is an independent Gaussian draw
 *   2. deep block   sweeps left to right; token t is shifted and scaled into
 *                   place given the tokens before it (a rough draft)
 *   3. shallow      quick passes in alternating directions refine the draft
 *   4. chunk        smooth trajectories; the flow is invertible end to end
 *
 * The flow here is hand-built, not learned, but it is a real one: every block
 * is an invertible, causal, per-token affine map (see hero-flow.test.js).
 *
 * Usage:
 *   <div id="hero" style="height: 400px; background: #000"></div>
 *   <script src="hero-flow.js"></script>
 *   <script>HeroFlow.mount(document.getElementById('hero'));</script>
 * or just add the attribute:  <div data-hero-flow></div>
 */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  } else {
    root.HeroFlow = api;
  }
  if (typeof document !== 'undefined') {
    var auto = function () {
      var nodes = document.querySelectorAll('[data-hero-flow]');
      for (var i = 0; i < nodes.length; i++) {
        if (!nodes[i].__heroFlow) nodes[i].__heroFlow = api.mount(nodes[i]);
      }
    };
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', auto);
    } else {
      auto();
    }
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ===========================================================================
  // Core: the toy flow. Pure functions, no DOM. Units: y in [-1, 1] is the band.
  // ===========================================================================

  var JITTER = 0.27;        // deep block: per-token noise scale, in ribbon widths
  var LANE_MEMORY = 3;      // deep block: how long a sample keeps its lane, in chunk lengths
  var SMOOTH = 0.75;        // shallow block: how strongly a token leans on its neighbour
  var RIBBON = 0.105;       // std of one strand of trajectories, in band units
  var REF_LIMIT = 0.55;     // strand centre-lines stay within this much of the band
  var TERCILE = 0.4307;     // splits a unit Gaussian into three equal shares

  function makeRng(seed) {
    var s = (seed >>> 0) || 1;
    return function () {
      s = (s + 0x6D2B79F5) | 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussianVector(rng, n) {
    var out = new Float64Array(n);
    for (var i = 0; i < n; i += 2) {
      var u = Math.max(rng(), 1e-12);
      var v = rng();
      var r = Math.sqrt(-2 * Math.log(u));
      out[i] = r * Math.cos(2 * Math.PI * v);
      if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
    }
    return out;
  }

  function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

  function smoothstep(a, b, v) {
    var k = clamp01((v - a) / (b - a));
    return k * k * (3 - 2 * k);
  }

  // A scene is the "conditioning": where the trajectory distribution lives.
  // One path that forks into K strands (and, for an "eye", merges again).
  function makeScene(rng, T) {
    var K = rng() < 0.45 ? 3 : 2;
    var eye = rng() < 0.55;
    var open = 0.04 + 0.04 * rng();
    var ramp = 0.16 + 0.04 * rng();
    var close = 0.75 + 0.04 * rng();
    var sep = K === 3 ? 0.40 + 0.06 * rng() : 0.30 + 0.07 * rng();

    var wave = function (amp, freq) {
      var phase = rng();
      return function (tau) { return amp * Math.sin(2 * Math.PI * (freq * tau + phase)); };
    };
    var base1 = wave(0.10 + 0.07 * rng(), 0.45 + 0.4 * rng());
    var base2 = wave(0.04 + 0.03 * rng(), 1.2 + 0.8 * rng());
    var breathe = wave(0.22, 0.6 + 0.6 * rng());

    var gate = new Float64Array(T);
    var width = new Float64Array(T);
    var ref = [];
    var k, t, tau;
    for (k = 0; k < K; k++) ref.push(new Float64Array(T));
    var wiggles = [];
    for (k = 0; k < K; k++) wiggles.push(wave(0.05, 0.7 + 0.9 * rng()));

    var peak = 0;
    for (t = 0; t < T; t++) {
      tau = T > 1 ? t / (T - 1) : 0;
      gate[t] = smoothstep(open, open + ramp, tau) *
        (eye ? 1 - smoothstep(close, close + ramp, tau) : 1);
      width[t] = RIBBON * (1 + breathe(tau));
      var base = base1(tau) + base2(tau);
      for (k = 0; k < K; k++) {
        var offset = (K === 3 ? k - 1 : 2 * k - 1) * sep + wiggles[k](tau);
        ref[k][t] = base + gate[t] * offset;
        peak = Math.max(peak, Math.abs(ref[k][t]));
      }
    }
    if (peak > REF_LIMIT) {
      for (k = 0; k < K; k++) for (t = 0; t < T; t++) ref[k][t] *= REF_LIMIT / peak;
    }

    // Lane memory: rho per token, and the gain that keeps the lane at unit std.
    var rho = Math.exp(-1 / (LANE_MEMORY * T));
    var gain = Math.sqrt(1 - rho * rho) / JITTER;

    return {
      T: T,
      K: K,
      ref: ref,
      gate: gate,
      width: width,
      deep: { gain: gain, carry: (rho - 1 + gain) / gain, jitter: JITTER },
      blocks: [
        { kind: 'deep', dir: 1 },
        { kind: 'shallow', dir: -1 },
        { kind: 'shallow', dir: 1 },
      ],
    };
  }

  function pickStrand(K, lane) {
    if (K === 2) return lane >= 0 ? 1 : 0;
    return lane < -TERCILE ? 0 : lane > TERCILE ? 2 : 1;
  }

  // Walks the deep block left to right. `lane` summarises the tokens so far;
  // it alone decides the shift (which strand, and where in it) for the next one.
  function walkDeep(scene, input, invert) {
    var T = scene.T;
    var d = scene.deep;
    var out = new Float64Array(T);
    var lane = 0;
    var strand = 0;
    for (var t = 0; t < T; t++) {
      if (t > 0 && scene.gate[t] > 0 && scene.gate[t - 1] === 0) {
        strand = pickStrand(scene.K, lane);
      }
      var shift = t === 0 ? 0 : d.carry * lane;
      var scale = t === 0 ? 1 : d.jitter;
      var u;
      if (invert) {
        u = (input[t] - scene.ref[strand][t]) / scene.width[t];
        out[t] = (u - shift) / scale;
      } else {
        u = shift + scale * input[t];
        out[t] = scene.ref[strand][t] + scene.width[t] * u;
      }
      lane = t === 0 ? u : (1 - d.gain) * lane + d.gain * u;
    }
    return out;
  }

  function deepBlock(scene, z) { return walkDeep(scene, z, false); }
  function invertDeepBlock(scene, x) { return walkDeep(scene, x, true); }

  // One shallow block: each token is pulled toward the token just refined.
  // dir = +1 runs left to right, -1 right to left.
  function shallowBlock(input, dir) {
    var T = input.length;
    var out = new Float64Array(T);
    for (var j = 0; j < T; j++) {
      var t = dir > 0 ? j : T - 1 - j;
      out[t] = j === 0 ? input[t] : (1 - SMOOTH) * input[t] + SMOOTH * out[t - dir];
    }
    return out;
  }

  function invertShallowBlock(output, dir) {
    var T = output.length;
    var input = new Float64Array(T);
    for (var j = 0; j < T; j++) {
      var t = dir > 0 ? j : T - 1 - j;
      input[t] = j === 0 ? output[t] : (output[t] - SMOOTH * output[t - dir]) / (1 - SMOOTH);
    }
    return input;
  }

  // Noise -> chunk. Returns the noise followed by the state after each block.
  function sampleChunk(scene, z) {
    var stages = [z];
    var x = z;
    for (var b = 0; b < scene.blocks.length; b++) {
      var block = scene.blocks[b];
      x = block.kind === 'deep' ? deepBlock(scene, x) : shallowBlock(x, block.dir);
      stages.push(x);
    }
    return stages;
  }

  // Chunk -> noise: the same blocks, undone in reverse order.
  function invertChunk(scene, x) {
    for (var b = scene.blocks.length - 1; b >= 0; b--) {
      var block = scene.blocks[b];
      x = block.kind === 'deep' ? invertDeepBlock(scene, x) : invertShallowBlock(x, block.dir);
    }
    return x;
  }

  // The loop: noise, one sweep per block, hold, dissolve. Durations in seconds.
  function makeTimeline(blocks, dur) {
    var spans = [{ phase: 'noise', block: -1, dir: 0, len: dur.noise }];
    for (var b = 0; b < blocks.length; b++) {
      spans.push({ phase: 'sweep', block: b, dir: blocks[b].dir, len: dur[blocks[b].kind] });
    }
    spans.push({ phase: 'hold', block: -1, dir: 0, len: dur.hold });
    spans.push({ phase: 'dissolve', block: -1, dir: 0, len: dur.dissolve });

    var duration = 0;
    for (var i = 0; i < spans.length; i++) duration += spans[i].len;

    return {
      duration: duration,
      at: function (time) {
        var t = ((time % duration) + duration) % duration;
        for (var i = 0; i < spans.length; i++) {
          var s = spans[i];
          if (t < s.len || i === spans.length - 1) {
            return { phase: s.phase, block: s.block, dir: s.dir, k: clamp01(t / s.len) };
          }
          t -= s.len;
        }
      },
    };
  }

  // How far a token has moved (0..1) when the sweep is a fraction k done.
  // `pos` is the token's place in the block's order; `width` is how many
  // tokens are in motion at once.
  function tokenProgress(k, pos, count, width) {
    return clamp01((k * (count - 1 + width) - pos) / width);
  }

  var core = {
    makeRng: makeRng,
    gaussianVector: gaussianVector,
    makeScene: makeScene,
    deepBlock: deepBlock,
    shallowBlock: shallowBlock,
    sampleChunk: sampleChunk,
    invertChunk: invertChunk,
    makeTimeline: makeTimeline,
    tokenProgress: tokenProgress,
  };

  // ===========================================================================
  // Renderer: draws the flow on a canvas that fills the element it is mounted in.
  // ===========================================================================

  var TAU = Math.PI * 2;
  var NOISE_SCALE = 0.33;   // on-screen std of the noise, in band units
  var OVERSCAN = 3;         // tokens hidden past each edge, so curves run off-screen
  var TOKEN_GAP = 14;       // target pixels between tokens
  var FRONT = 12;           // tokens in motion at once during a sweep
  var STAGGER = 4;          // how unevenly samples arrive within a sweep, in tokens
  var MIX_LEVELS = 8;       // colour steps between noise grey and trajectory colour
  var SCATTER_SPREAD = 0.4; // dissolve: fraction of the phase over which dots leave
  var COMETS = 5;
  var COMET_TAIL = 16;      // tokens

  var DEFAULTS = {
    speed: 1,
    seed: 0,                // 0 = different every load
    samples: 0,             // 0 = pick from the width
    colors: ['#58c4dd', '#8f7cf0', '#ff7aa8'],
    dotColor: '#a3acd4',
    accent: '#ffe9a8',
    sweepColor: '#b9c4ff',
    durations: { noise: 0.5, deep: 1.7, shallow: 0.6, hold: 2.4, dissolve: 1.1 },
  };

  function easeInOut(p) {
    return p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
  }

  // Uniform Catmull-Rom through evenly spaced samples, at fractional index f.
  function splineAt(arr, f) {
    var last = arr.length - 1;
    var i = Math.max(0, Math.min(last - 1, Math.floor(f)));
    var u = f - i;
    var p0 = arr[Math.max(0, i - 1)];
    var p1 = arr[i];
    var p2 = arr[i + 1];
    var p3 = arr[Math.min(last, i + 2)];
    return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u +
      (3 * p1 - p0 - 3 * p2 + p3) * u * u * u);
  }

  function readDataset(el) {
    var d = el.dataset || {};
    var out = {};
    if (d.speed != null) out.speed = parseFloat(d.speed) || 1;
    if (d.seed != null) out.seed = parseInt(d.seed, 10) || 0;
    if (d.samples != null) out.samples = parseInt(d.samples, 10) || 0;
    return out;
  }

  function mount(el, options) {
    var opt = {};
    var sources = [DEFAULTS, readDataset(el), options || {}];
    for (var s = 0; s < sources.length; s++) {
      for (var key in sources[s]) opt[key] = sources[s][key];
    }
    opt.durations = Object.assign({}, DEFAULTS.durations, opt.durations);

    var rng = makeRng(opt.seed || ((Date.now() ^ (Math.random() * 0x7fffffff)) >>> 0));
    var reducedMotion = typeof matchMedia === 'function' &&
      matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (getComputedStyle(el).position === 'static') el.style.position = 'relative';

    var canvas = document.createElement('canvas');
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;display:block;pointer-events:none';
    el.insertBefore(canvas, el.firstChild);
    var ctx = canvas.getContext('2d');

    // ---- state -------------------------------------------------------------
    var W = 0, H = 0, dpr = 1, T = 0, N = 0, gap = TOKEN_GAP;
    var xs = null;          // token x positions, px
    var ys = null;          // current y of every dot, px        [n * T + t]
    var mix = null;         // 0 = noise grey, 1 = trajectory colour
    var prog = null;        // raw progress of a dot through the current move
    var level = null;       // mix quantised to MIX_LEVELS
    var lineY = null;       // scratch: one sample's curve, px
    var gradient = null;
    var cur = null, nxt = null, timeline = null;
    var time = 0, clock = 0, last = 0, raf = 0;
    var visible = true, paused = false, destroyed = false;

    function makeCycle() {
      var scene = makeScene(rng, T);
      var B = scene.blocks.length;
      var pos = [];
      var b, n, t;
      for (b = 0; b <= B; b++) pos.push([]);
      for (n = 0; n < N; n++) {
        var stages = sampleChunk(scene, gaussianVector(rng, T));
        for (b = 0; b <= B; b++) {
          var arr = new Float32Array(T);
          for (t = 0; t < T; t++) arr[t] = b === 0 ? NOISE_SCALE * stages[0][t] : stages[b][t];
          pos[b].push(arr);
        }
      }
      var stagger = new Float32Array(N);
      var shade = new Float32Array(N);
      for (n = 0; n < N; n++) {
        stagger[n] = STAGGER * rng();
        shade[n] = 0.5 + 0.5 * rng();
      }
      var twinkle = new Float32Array(N * T);
      var scatter = new Float32Array(N * T);
      for (var i = 0; i < N * T; i++) {
        twinkle[i] = TAU * rng();
        scatter[i] = SCATTER_SPREAD * rng();
      }
      var comets = [];
      for (var c = 0; c < COMETS; c++) {
        comets.push({ n: Math.floor((c + rng()) / COMETS * N), delay: (c + 0.6 * rng()) / COMETS * 0.45 });
      }
      return { scene: scene, pos: pos, stagger: stagger, shade: shade, twinkle: twinkle, scatter: scatter, comets: comets };
    }

    function layout() {
      var rect = el.getBoundingClientRect();
      W = Math.max(1, rect.width);
      H = Math.max(1, rect.height);
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);

      var inner = Math.max(28, Math.min(120, Math.round(W / TOKEN_GAP)));
      var newT = inner + 1 + 2 * OVERSCAN;
      var newN = opt.samples || (W < 640 ? 30 : 44);
      if (newT !== T || newN !== N) {
        T = newT;
        N = newN;
        ys = new Float32Array(N * T);
        mix = new Float32Array(N * T);
        prog = new Float32Array(N * T);
        level = new Uint8Array(N * T);
        lineY = new Float32Array(T);
        xs = new Float32Array(T);
        cur = makeCycle();
        nxt = makeCycle();
        timeline = makeTimeline(cur.scene.blocks, opt.durations);
      }
      gap = W / inner;
      for (var t = 0; t < T; t++) xs[t] = (t - OVERSCAN) * gap;

      gradient = ctx.createLinearGradient(0, 0, W, 0);
      for (var c = 0; c < opt.colors.length; c++) {
        gradient.addColorStop(opt.colors.length > 1 ? c / (opt.colors.length - 1) : 0, opt.colors[c]);
      }
    }

    // ---- drawing -----------------------------------------------------------

    // Smooth curve through lineY[a..b] (token indices, a < b).
    function traceCurve(a, b) {
      ctx.moveTo(xs[a], lineY[a]);
      for (var i = a; i < b; i++) {
        var y0 = lineY[i > a ? i - 1 : i];
        var y3 = lineY[i + 2 <= b ? i + 2 : b];
        ctx.bezierCurveTo(
          xs[i] + gap / 3, lineY[i] + (lineY[i + 1] - y0) / 6,
          xs[i + 1] - gap / 3, lineY[i + 1] - (y3 - lineY[i]) / 6,
          xs[i + 1], lineY[i + 1]);
      }
    }

    function strokeCurve(alpha) {
      ctx.strokeStyle = gradient;
      ctx.lineWidth = 4.5;
      ctx.globalAlpha = 0.07 * alpha;
      ctx.stroke();
      ctx.lineWidth = 1.1;
      ctx.globalAlpha = 0.62 * alpha;
      ctx.stroke();
    }

    function draw() {
      var st = timeline.at(time);
      var B = cur.scene.blocks.length;
      var mid = H / 2;
      var half = (H / 2) * 0.94;
      var sweeping = st.phase === 'sweep';
      var deepSweep = sweeping && cur.scene.blocks[st.block].kind === 'deep';
      var n, t, i, o;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.globalCompositeOperation = 'lighter';
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      // Where every dot is right now.
      var from, to;
      if (st.phase === 'noise') { from = to = cur.pos[0]; }
      else if (sweeping) { from = cur.pos[st.block]; to = cur.pos[st.block + 1]; }
      else if (st.phase === 'hold') { from = to = cur.pos[B]; }
      else { from = cur.pos[B]; to = nxt.pos[0]; }

      for (n = 0; n < N; n++) {
        var fr = from[n], tr = to[n];
        for (t = 0; t < T; t++) {
          i = n * T + t;
          var p = 0, e = 0, m = 0;
          if (sweeping) {
            o = st.dir > 0 ? t : T - 1 - t;
            p = tokenProgress(st.k, o + cur.stagger[n], T + STAGGER, FRONT);
            e = easeInOut(p);
            m = deepSweep ? e : 1;
          } else if (st.phase === 'hold') {
            m = 1;
          } else if (st.phase === 'dissolve') {
            p = clamp01((st.k - cur.scatter[i]) / (1 - SCATTER_SPREAD));
            e = easeInOut(p);
            m = 1 - e;
          }
          ys[i] = mid - (fr[t] + (tr[t] - fr[t]) * e) * half;
          mix[i] = m;
          prog[i] = p;
          level[i] = Math.round(m * (MIX_LEVELS - 1));
        }
      }

      // The glow that marks the block's position as it sweeps.
      if (sweeping) {
        var centre = st.k * (T - 1 + FRONT + STAGGER) - (FRONT + STAGGER) / 2;
        var fx = ((st.dir > 0 ? centre : T - 1 - centre) - OVERSCAN) * gap;
        var reach = deepSweep ? 110 : 80;
        var bar = ctx.createLinearGradient(fx - reach, 0, fx + reach, 0);
        bar.addColorStop(0, 'rgba(0,0,0,0)');
        bar.addColorStop(0.5, opt.sweepColor);
        bar.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = bar;
        ctx.globalAlpha = deepSweep ? 0.075 : 0.055;
        ctx.fillRect(fx - reach, 0, 2 * reach, H);
      }

      // Curves.
      if (st.phase !== 'noise') {
        var fade = st.phase === 'dissolve' ? 1 - smoothstep(0, 0.4, st.k) : 1;
        var finalPos = cur.pos[B];
        for (n = 0; fade > 0 && n < N; n++) {
          var base = n * T;
          var a = 0, b = T - 1;
          if (st.phase === 'dissolve') {
            for (t = 0; t < T; t++) lineY[t] = mid - finalPos[n][t] * half;
          } else {
            for (t = 0; t < T; t++) lineY[t] = ys[base + t];
          }
          if (deepSweep) {
            // Only the settled stretch is a curve; tokens still landing get a
            // straight thread that brightens as they arrive.
            var settled = -1;
            for (o = 0; o < T; o++) {
              t = st.dir > 0 ? o : T - 1 - o;
              if (mix[base + t] < 0.995) break;
              settled = o;
            }
            for (o = Math.max(1, settled + 1); o < T; o++) {
              t = st.dir > 0 ? o : T - 1 - o;
              var arriving = mix[base + t];
              if (arriving < 0.02) break;
              ctx.beginPath();
              ctx.moveTo(xs[t - st.dir], lineY[t - st.dir]);
              ctx.lineTo(xs[t], lineY[t]);
              ctx.strokeStyle = gradient;
              ctx.lineWidth = 1.1;
              ctx.globalAlpha = 0.62 * cur.shade[n] * arriving * arriving;
              ctx.stroke();
            }
            if (settled < 1) continue;
            if (st.dir > 0) { a = 0; b = settled; } else { a = T - 1 - settled; b = T - 1; }
          }
          ctx.beginPath();
          traceCurve(a, b);
          strokeCurve(cur.shade[n] * fade);
        }
      }

      // Dots, batched by how far each has turned from noise into trajectory.
      var twinkle = st.phase === 'dissolve' ? nxt.twinkle : cur.twinkle;
      var beads = 0.8;
      if (st.phase === 'hold') beads = 0.8 - 0.5 * smoothstep(0.05, 0.4, st.k);
      if (st.phase === 'dissolve') beads = 0.3 + 0.5 * smoothstep(0, 0.25, st.k);
      for (var L = 0; L < MIX_LEVELS; L++) {
        var any = false;
        ctx.beginPath();
        for (n = 0; n < N; n++) {
          for (t = OVERSCAN - 1; t <= T - OVERSCAN; t++) {
            i = n * T + t;
            if (level[i] !== L) continue;
            var moving = Math.sin(Math.PI * prog[i]);
            var r = (1 - mix[i]) * (1.3 + 0.45 * Math.sin(clock * 2.2 + twinkle[i])) +
              mix[i] * 1.0 + 0.7 * moving;
            ctx.moveTo(xs[t] + r, ys[i]);
            ctx.arc(xs[t], ys[i], r, 0, TAU);
            any = true;
          }
        }
        if (!any) continue;
        var share = L / (MIX_LEVELS - 1);
        if (share < 1) {
          ctx.fillStyle = opt.dotColor;
          ctx.globalAlpha = 0.8 * (1 - share);
          ctx.fill();
        }
        if (share > 0) {
          ctx.fillStyle = gradient;
          ctx.globalAlpha = beads * share;
          ctx.fill();
        }
      }

      // Tokens in flight: a warm streak behind each, strongest mid-move.
      if (sweeping) {
        var fr2 = cur.pos[st.block], to2 = cur.pos[st.block + 1];
        for (var band = 1; band <= 3; band++) {
          ctx.beginPath();
          for (n = 0; n < N; n++) {
            for (t = OVERSCAN - 1; t <= T - OVERSCAN; t++) {
              i = n * T + t;
              if (prog[i] <= 0 || prog[i] >= 1) continue;
              var glow = Math.sin(Math.PI * prog[i]);
              if (Math.min(3, 1 + Math.floor(glow * 3)) !== band) continue;
              var eBack = easeInOut(Math.max(0, prog[i] - 0.22));
              var yBack = mid - (fr2[n][t] + (to2[n][t] - fr2[n][t]) * eBack) * half;
              ctx.moveTo(xs[t], yBack);
              ctx.lineTo(xs[t], ys[i]);
              ctx.moveTo(xs[t] + 1.6, ys[i]);
              ctx.arc(xs[t], ys[i], 1.6, 0, TAU);
            }
          }
          ctx.strokeStyle = opt.accent;
          ctx.fillStyle = opt.accent;
          ctx.lineWidth = 1.2;
          ctx.globalAlpha = (deepSweep ? 0.3 : 0.2) * band / 3;
          ctx.stroke();
          ctx.globalAlpha = (deepSweep ? 0.75 : 0.5) * band / 3;
          ctx.fill();
        }
      }

      // The chunk being played out: a few bright points run along their curves.
      if (st.phase === 'hold' && !reducedMotion) {
        var fin = cur.pos[B];
        for (var c = 0; c < cur.comets.length; c++) {
          var comet = cur.comets[c];
          var head = (st.k - comet.delay) / 0.5 * (T - 1 + COMET_TAIL);
          if (head <= 0 || head - COMET_TAIL >= T - 1) continue;
          var path = fin[comet.n];
          var start = Math.max(0, head - COMET_TAIL);
          var end = Math.min(T - 1, head);
          ctx.strokeStyle = opt.accent;
          ctx.lineWidth = 2;
          var px = (start - OVERSCAN) * gap;
          var py = mid - splineAt(path, start) * half;
          for (var f = start + 0.5; f <= end + 1e-6; f += 0.5) {
            var qx = (f - OVERSCAN) * gap;
            var qy = mid - splineAt(path, f) * half;
            var near = 1 - (head - f) / COMET_TAIL;
            ctx.beginPath();
            ctx.moveTo(px, py);
            ctx.lineTo(qx, qy);
            ctx.globalAlpha = 0.85 * near * near;
            ctx.stroke();
            px = qx; py = qy;
          }
          if (head <= T - 1) {
            ctx.fillStyle = opt.accent;
            ctx.beginPath();
            ctx.arc(px, py, 8, 0, TAU);
            ctx.globalAlpha = 0.2;
            ctx.fill();
            ctx.beginPath();
            ctx.arc(px, py, 2.8, 0, TAU);
            ctx.globalAlpha = 1;
            ctx.fill();
          }
        }
      }

      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
    }

    // ---- loop --------------------------------------------------------------

    function advance(dt) {
      time += dt;
      clock += dt;
      while (time >= timeline.duration) {
        time -= timeline.duration;
        cur = nxt;
        nxt = makeCycle();
      }
    }

    function frame(now) {
      raf = 0;
      if (destroyed || paused || !visible) return;
      advance(Math.min(0.05, (now - last) / 1000) * opt.speed);
      last = now;
      draw();
      raf = requestAnimationFrame(frame);
    }

    function start() {
      if (raf || destroyed || paused || !visible || reducedMotion) return;
      last = performance.now();
      raf = requestAnimationFrame(frame);
    }

    function stop() {
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
    }

    function holdStart() {
      var d = opt.durations;
      var sweeps = 0;
      for (var b = 0; b < cur.scene.blocks.length; b++) sweeps += d[cur.scene.blocks[b].kind];
      return d.noise + sweeps;
    }

    layout();
    if (reducedMotion) time = holdStart() + 0.01;   // a still frame of the finished chunk
    draw();

    var resizeObserver = null, intersectionObserver = null;
    if (typeof ResizeObserver === 'function') {
      resizeObserver = new ResizeObserver(function () {
        layout();
        draw();
      });
      resizeObserver.observe(el);
    }
    if (typeof IntersectionObserver === 'function') {
      intersectionObserver = new IntersectionObserver(function (entries) {
        visible = entries[entries.length - 1].isIntersecting;
        if (visible) start(); else stop();
      });
      intersectionObserver.observe(el);
    }
    start();

    return {
      get duration() { return timeline.duration; },
      play: function () { paused = false; start(); },
      pause: function () { paused = true; stop(); },
      // Jump to a moment in the loop (seconds) and draw it.
      seek: function (seconds) {
        time = ((seconds % timeline.duration) + timeline.duration) % timeline.duration;
        clock = time;
        draw();
      },
      destroy: function () {
        destroyed = true;
        stop();
        if (resizeObserver) resizeObserver.disconnect();
        if (intersectionObserver) intersectionObserver.disconnect();
        if (canvas.parentNode) canvas.parentNode.removeChild(canvas);
      },
    };
  }

  return { core: core, mount: mount };
});
