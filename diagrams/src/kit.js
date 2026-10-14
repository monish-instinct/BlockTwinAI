// Draws orthogonal connectors between elements by id, on an SVG layer over .canvas.
// wire('a:right:0.5', 'b:left', {label, color, dash, via:[{x},{y}], mid, side, at, seg})
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const C = { line: '#475569', data: '#0e7490', gen: '#6d28d9', gov: '#b45309', ledger: '#047857', exec: '#be123c', phys: '#475569', muted: '#94a3b8' };
  let svg, canvas, defs;
  function el(name, attrs) { const e = document.createElementNS(NS, name); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; }
  function init() {
    canvas = document.querySelector('.canvas');
    svg = el('svg', { class: 'wires', width: canvas.offsetWidth, height: canvas.offsetHeight });
    defs = el('defs', {}); svg.appendChild(defs); canvas.appendChild(svg);
  }
  function marker(color) {
    const id = 'arr-' + color.replace('#', '');
    if (!document.getElementById(id)) {
      const m = el('marker', { id, viewBox: '0 0 10 10', refX: '9', refY: '5', markerWidth: '6.5', markerHeight: '6.5', orient: 'auto-start-reverse' });
      m.appendChild(el('path', { d: 'M0 0L10 5L0 10z', fill: color })); defs.appendChild(m);
    }
    return id;
  }
  function rect(id) {
    const e = document.getElementById(id); if (!e) throw new Error('missing #' + id);
    const r = e.getBoundingClientRect(), c = canvas.getBoundingClientRect();
    const l = r.left - c.left, t = r.top - c.top;
    return { l, t, r: l + r.width, b: t + r.height, w: r.width, h: r.height, cx: l + r.width / 2, cy: t + r.height / 2 };
  }
  function anchor(R, side, f) {
    if (side === 'top') return { x: R.l + R.w * f, y: R.t };
    if (side === 'bottom') return { x: R.l + R.w * f, y: R.b };
    if (side === 'left') return { x: R.l, y: R.t + R.h * f };
    return { x: R.r, y: R.t + R.h * f };
  }
  function parse(s) { const [id, side, f] = s.split(':'); return { id, side, f: f === undefined ? 0.5 : parseFloat(f) }; }
  const vert = s => s === 'top' || s === 'bottom';
  function route(p1, s1, p2, s2, o) {
    const pts = [p1];
    if (o.via) {
      let cur = p1;
      for (const w of o.via) { const n = { x: w.x !== undefined ? w.x : cur.x, y: w.y !== undefined ? w.y : cur.y }; pts.push(n); cur = n; }
      if (vert(s2)) { if (Math.abs(cur.x - p2.x) > 0.5) pts.push({ x: p2.x, y: cur.y }); }
      else if (Math.abs(cur.y - p2.y) > 0.5) pts.push({ x: cur.x, y: p2.y });
      pts.push(p2); return pts;
    }
    if (vert(s1) && vert(s2)) {
      if (Math.abs(p1.x - p2.x) < 0.5) { pts.push(p2); return pts; }
      const my = o.mid !== undefined ? o.mid : (p1.y + p2.y) / 2; pts.push({ x: p1.x, y: my }, { x: p2.x, y: my }, p2); return pts;
    }
    if (!vert(s1) && !vert(s2)) {
      if (Math.abs(p1.y - p2.y) < 0.5) { pts.push(p2); return pts; }
      const mx = o.mid !== undefined ? o.mid : (p1.x + p2.x) / 2; pts.push({ x: mx, y: p1.y }, { x: mx, y: p2.y }, p2); return pts;
    }
    if (vert(s1)) { pts.push({ x: p1.x, y: p2.y }, p2); return pts; }
    pts.push({ x: p2.x, y: p1.y }, p2); return pts;
  }
  function rounded(pts, rad) {
    let d = `M${pts[0].x} ${pts[0].y}`;
    for (let i = 1; i < pts.length - 1; i++) {
      const a0 = pts[i - 1], a1 = pts[i], a2 = pts[i + 1];
      const d1 = Math.hypot(a1.x - a0.x, a1.y - a0.y), d2 = Math.hypot(a2.x - a1.x, a2.y - a1.y);
      if (d1 < 0.5 || d2 < 0.5) continue;
      const r = Math.min(rad, d1 / 2, d2 / 2);
      const p = { x: a1.x + (a0.x - a1.x) * r / d1, y: a1.y + (a0.y - a1.y) * r / d1 };
      const q = { x: a1.x + (a2.x - a1.x) * r / d2, y: a1.y + (a2.y - a1.y) * r / d2 };
      d += ` L${p.x} ${p.y} Q${a1.x} ${a1.y} ${q.x} ${q.y}`;
    }
    const z = pts[pts.length - 1]; return d + ` L${z.x} ${z.y}`;
  }
  function label(pts, o) {
    let si = o.seg;
    if (si === undefined) { let best = -1; for (let i = 0; i < pts.length - 1; i++) { const L = Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y); if (L > best) { best = L; si = i; } } }
    if (si < 0) si = pts.length - 1 + si;
    const p = pts[si], q = pts[si + 1];
    const horiz = Math.abs(q.y - p.y) < Math.abs(q.x - p.x);
    const t = o.at !== undefined ? o.at : 0.5;
    const x = p.x + (q.x - p.x) * t, y = p.y + (q.y - p.y) * t;
    const lines = o.label.split('\n'), fs = o.fs || 13, lh = fs * 1.28;
    const g = el('g', {}); svg.appendChild(g);
    const color = o.lcolor || '#334155';
    const texts = lines.map(s => { const tx = el('text', { 'font-size': fs, fill: color, 'font-weight': o.lweight || 550 }); tx.textContent = s; g.appendChild(tx); return tx; });
    const W = Math.max(...texts.map(tx => tx.getComputedTextLength())) + 10, H = lines.length * lh + 5;
    const side = o.side || (horiz ? 'above' : 'right');
    let bx, by;
    if (side === 'center') { bx = x - W / 2; by = y - H / 2; }
    else if (horiz) { bx = x - W / 2; by = side === 'above' ? y - H - 3 : y + 3; }
    else { by = y - H / 2; bx = side === 'right' ? x + 5 : x - W - 5; }
    bx += o.dx || 0; by += o.dy || 0;
    g.insertBefore(el('rect', { x: bx, y: by, width: W, height: H, rx: 5, fill: '#ffffff', 'fill-opacity': o.opaque ? 1 : 0.94 }), g.firstChild);
    texts.forEach((tx, i) => { tx.setAttribute('x', bx + W / 2); tx.setAttribute('text-anchor', 'middle'); tx.setAttribute('y', by + 2.5 + lh * (i + 1) - lh * 0.24); });
  }
  function wire(from, to, o = {}) {
    const a = parse(from), b = parse(to);
    const pts = route(anchor(rect(a.id), a.side, a.f), a.side, anchor(rect(b.id), b.side, b.f), b.side, o);
    const color = C[o.color || 'line'] || o.color;
    const path = el('path', { d: rounded(pts, 9), fill: 'none', stroke: color, 'stroke-width': o.width || 1.8, 'stroke-linejoin': 'round' });
    if (o.dash) path.setAttribute('stroke-dasharray', o.dash === true ? '6 5' : o.dash);
    if (!o.noArrow) path.setAttribute('marker-end', `url(#${marker(color)})`);
    if (o.both) path.setAttribute('marker-start', `url(#${marker(color)})`);
    svg.insertBefore(path, svg.childNodes[1] || null);
    if (o.label) label(pts, o);
    return pts;
  }
  function done() {
    const h = Math.ceil(canvas.getBoundingClientRect().height);
    svg.setAttribute('height', h);
    document.body.setAttribute('data-height', h);
    const st = document.createElement('style');
    st.textContent = `@page{size:${canvas.offsetWidth}px ${h}px;margin:0}`;
    document.head.appendChild(st);
  }
  window.Kit = { init, wire, rect, done, svg: () => svg };
})();
