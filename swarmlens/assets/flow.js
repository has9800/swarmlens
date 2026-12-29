"use strict";
const $ = (id) => document.getElementById(id);
const decode = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const bit = (array, k) => (array[k >> 3] >> (k & 7)) & 1;
const fmt = (n) => n.toLocaleString("en-US"),
  pad = (n, k = 2) => String(n).padStart(k, "0"),
  aid = (i) => "A" + pad(i, 5);
const num = (x) => (x >= 0 ? "+" : "") + x.toFixed(3),
  pct = (x) => (x * 100).toFixed(x > 0 && x < 0.1 ? 2 : 1) + "%";
const el = (tag, txt, cls) => {
  let e = document.createElement(tag);
  if (txt !== undefined) e.textContent = txt;
  if (cls) e.className = cls;
  return e;
};
function button(txt, handler, cls, desc) {
  const b = el("button", txt, cls);
  b.onclick = handler;
  if (desc) {
    b.title = desc;
    b.setAttribute("aria-label", desc);
  }
  return b;
}
function pressed(b, on) {
  b.setAttribute("aria-pressed", String(on));
  return b;
}
// Only the relay task has this two-recipient routing rule. During a run we
// draw links only between completed rounds and leave future rounds blank.
let flowObserver;
function drawFlow(N, T, Q, out, onSelect, S = {}) {
  const count = Math.min(N, 24),
    size = Math.ceil(N / count),
    bands = Math.ceil(N / size);
  const w = Math.max(340, T * 22),
    h = 205,
    dx = w / T,
    dy = h / bands;
  const x = (r) => (r - 0.5) * dx,
    y = (b) => (b + 0.5) * dy;
  let paths = "",
    dots = "";
  for (let r = 1; r <= Q.length; r++) {
    let active = Array(bands).fill(0),
      routes = new Map();
    for (let i = 0; i < N; i++) {
      if (!out(r, i)) continue;
      const b = Math.floor(i / size);
      active[b]++;
      if (r < Q.length)
        for (const child of [(2 * i) % N, (2 * i + 1) % N]) {
          const k = b * bands + Math.floor(child / size);
          routes.set(k, (routes.get(k) || 0) + 1);
        }
    }
    for (const [key, n] of routes) {
      let a = y(Math.floor(key / bands)),
        b = y(key % bands),
        mid = x(r) + dx / 2;
      paths +=
        '<path d="M' +
        x(r) +
        " " +
        a +
        " C" +
        mid +
        " " +
        a +
        " " +
        mid +
        " " +
        b +
        " " +
        x(r + 1) +
        " " +
        b +
        '" fill="none" stroke="#50dabb" stroke-width="' +
        (0.98 + (n / size) * 1.65) +
        '" opacity="' +
        (0.67 - (0.33 * n) / size) +
        '" vector-effect="non-scaling-stroke"/>';
    }
    active.forEach((v, b) => {
      let radius = v ? 2.2 + Math.min(1, v / size) : 1.55;
      let source = r === S.round && Math.floor(S.agent / size) === b;
      dots +=
        '<g transform="translate(' +
        x(r) +
        " " +
        y(b) +
        ')"><circle data-r="' +
        radius +
        '" fill="' +
        (source ? "#fff" : v ? "#78f2ce" : "#465975") +
        '"/>' +
        (source
          ? '<circle data-r="5.4" stroke="#72efcb" fill="none" stroke-width="1.1" vector-effect="non-scaling-stroke"/>'
          : "") +
        "</g>";
    });
  }
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 " + w + " " + h);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = paths + dots;
  const parent = $("flow");
  parent.style.minWidth = Math.max(270, T * 18) + "px";
  parent.replaceChildren(svg);
  const rescale = () => {
    let scale = w / Math.max(1, svg.getBoundingClientRect().width);
    svg.querySelectorAll("circle").forEach((c) => {
      c.setAttribute("r", c.dataset.r);
      c.setAttribute("transform", "scale(" + scale + " 1)");
    });
  };
  flowObserver?.disconnect();
  flowObserver = new ResizeObserver(rescale);
  flowObserver.observe(parent);
  for (let r = 1; r <= T; r++) {
    const row = Q[r - 1];
    const b = button(
      pad(r),
      () => onSelect(r),
      "round",
      "Round " + r + (row ? " · " + fmt(row.observed) + " agents sending 1" : " pending"),
    );
    b.disabled = !row;
    parent.append(b);
  }
  $("graphLabel").textContent = "Rounds 01–" + pad(T) + " · Up to " + fmt(size) + " IDs per dot";
}
