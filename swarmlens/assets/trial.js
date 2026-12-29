"use strict";
const $ = (id) => document.getElementById(id);
const D = JSON.parse($("record").textContent),
  M = D.meta,
  R = D.result,
  F = D.profiles,
  P = R.patch,
  S = R.detected;
const N = M.agents,
  T = M.rounds,
  G = S.group_size,
  K = Math.ceil(N / G),
  Q = R.trajectory;
const decode = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const codes = decode(D.codes),
  retained = decode(D.retained),
  alt = decode(D.alternate);
const bit = (array, k) => (array[k >> 3] >> (k & 7)) & 1;
const fmt = (n) => n.toLocaleString("en-US"),
  pad = (n, k = 2) => String(n).padStart(k, "0"),
  aid = (i) => "A" + pad(i, 5);
const num = (x) => (x >= 0 ? "+" : "") + x.toFixed(3),
  pct = (x) => (x * 100).toFixed(x > 0 && x < 0.1 ? 2 : 1) + "%";
const code = (r, a) => codes[(r - 1) * N + a],
  out = (r, a) => F.output[code(r, a)],
  other = (r, a) => bit(alt, (r - 1) * N + a);
// Each marker owns eight consecutive cases. Its all-zero inbox is the first.
const shifts = F.residual.map((v, i) => {
  const baseline = F.residual[i - (i % 8)].flat();
  return Math.hypot(...v.flat().map((x, j) => x - baseline[j]));
});
const maxShift = Math.max(0.001, ...shifts);
const pos = (r, a) => shifts[code(r, a)];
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
function table(headers, rows, highlight = -1) {
  let t = el("table"),
    head = t.createTHead().insertRow(),
    body = t.createTBody();
  headers.forEach((x) => head.append(el("th", x)));
  rows.forEach((cells, i) => {
    let row = body.insertRow();
    if (i === highlight) row.className = "em";
    cells.forEach((x) => (row.insertCell().textContent = x));
  });
  return t;
}
function segment(id, count, prefix, selected, fn) {
  $(id).replaceChildren(
    ...Array.from({ length: count }, (_, i) =>
      pressed(
        button(prefix + i, () => fn(i), null, (id == "layers" ? "Layer " : "Head ") + i),
        i === selected,
      ),
    ),
  );
}
let round = Math.max(2, Q.find((x) => x.observed >= N * 0.2)?.round || T),
  agent = S.agent,
  layer = P.layer,
  head = P.head,
  feature = 0,
  timer;
function changePage(which) {
  stop();
  document.querySelectorAll("[data-page]").forEach((b) => {
    const match = b.dataset.page === which;
    b.setAttribute("aria-current", String(match));
    $(b.dataset.page).hidden = !match;
  });
  window.scrollTo(0, 0);
}
document.querySelectorAll("[data-page]").forEach((b) => (b.onclick = () => changePage(b.dataset.page)));
$("save").onclick = () => {
  let url = URL.createObjectURL(new Blob([JSON.stringify(R, null, 2)], { type: "application/json" }));
  const a = el("a");
  a.href = url;
  a.download = "SwarmLens-trial.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$("meta").textContent =
  fmt(N) + " logical agents  ·  " + T + " rounds  ·  " + fmt(R.checks.links) + " messages";
$("compare").onclick = () => changePage("intervention");
$("methods").onclick = () => changePage("notes");
$("back").onclick = () => changePage("explorer");
$("openSender").onclick = $("source").onclick = () => {
  changePage("explorer");
  selectRound(S.round, S.agent);
};
$("firstNote").textContent =
  "Round " +
  S.round +
  " · Group " +
  pad(S.group) +
  " · " +
  aid(S.agent) +
  ". Only " +
  S.count_above_noise +
  " of " +
  fmt(N) +
  " agents exceeded the noise threshold.";
$("originLink").onclick = () => {
  $("source").click();
  $("inspect").scrollIntoView({ block: "nearest" });
};
function stop() {
  clearInterval(timer);
  timer = null;
  $("playIcon").textContent = "▶";
  $("playText").textContent = "Play rounds";
}
$("play").onclick = () => {
  if (timer) return stop();
  selectRound(1);
  $("playIcon").textContent = "Ⅱ";
  $("playText").textContent = "Pause";
  timer = setInterval(() => {
    if (round >= T) return stop();
    selectRound(round + 1);
    if (round === T) stop();
  }, 690);
};
$("prev").onclick = () => {
  stop();
  selectRound(round - 1);
};
$("next").onclick = () => {
  stop();
  selectRound(round + 1);
};
$("find").onsubmit = (e) => {
  e.preventDefault();
  stop();
  const v = $("agentId").value.trim().replace(/^A/i, "");
  if (!/^\d+$/.test(v) || +v >= N) {
    $("error").textContent = "Use ID 0–" + (N - 1);
    return;
  }
  selectRound(round, +v);
  $("agentId").value = "";
};
// The verifier has checked every link against this two-child routing rule.
function drawFlow() {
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
  for (let r = 1; r <= T; r++) {
    let active = Array(bands).fill(0),
      routes = new Map();
    for (let i = 0; i < N; i++) {
      if (!out(r, i)) continue;
      const b = Math.floor(i / size);
      active[b]++;
      if (r < T)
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
  parent.append(svg);
  const rescale = () => {
    let scale = w / Math.max(1, svg.getBoundingClientRect().width);
    svg.querySelectorAll("circle").forEach((c) => {
      c.setAttribute("r", c.dataset.r);
      c.setAttribute("transform", "scale(" + scale + " 1)");
    });
  };
  new ResizeObserver(rescale).observe(parent);
  Q.forEach((row) => {
    const r = row.round;
    const b = button(
      pad(r),
      () => {
        stop();
        selectRound(r);
      },
      "round",
      "Round " + r + " · " + fmt(row.observed) + " agents sending 1",
    );
    parent.append(b);
  });
  $("graphLabel").textContent = "Rounds 01–" + pad(T) + " · Up to " + fmt(size) + " IDs per dot";
}
function drawSummary() {
  const now = Q[round - 1];
  $("roundTitle").textContent = "Round " + pad(round) + " / " + T;
  $("next").disabled = round === T;
  $("prev").disabled = round === 1;
  $("active").textContent = $("observed").textContent = fmt(now.observed);
  $("rate").textContent = pct(now.observed / N);
  $("patched").textContent = fmt(now.patched);
  const x = (i) => 5 + (228 * i) / (T - 1),
    y = (v) => 68 - (61 * v) / N;
  let svg = [0, 0.5, 1]
    .map((z) => '<path d="M5 ' + y(z) + 'h228" stroke="#354863" stroke-dasharray="3 4"/>')
    .join("");
  svg += '<path d="M' + x(round - 1) + ' 4v65" stroke="#8495ab"/>';
  for (let [key, c] of [
    ["observed", "#72efcb"],
    ["patched", "#ffa97b"],
  ]) {
    svg +=
      '<polyline points="' +
      Q.map((q, i) => x(i) + "," + y(q[key])).join(" ") +
      '" fill="none" stroke="' +
      c +
      '" stroke-width="2.4" stroke-linejoin="round" ' +
      (key == "patched" ? 'stroke-dasharray="4 3"' : "") +
      "/>";
    svg += '<circle cx="' + x(round - 1) + '" cy="' + y(now[key]) + '" r="3.7" fill="' + c + '"/>';
  }
  $("curve").innerHTML = svg;
  const buttons = document.querySelectorAll(".round");
  buttons.forEach((b, i) => pressed(b, round === i + 1));
  const sc = $("flow").parentElement,
    b = buttons[round - 1];
  if (b.offsetLeft < sc.scrollLeft || b.offsetLeft + b.clientWidth > sc.scrollLeft + sc.clientWidth)
    sc.scrollLeft = b.offsetLeft - sc.clientWidth / 2;
}
let groups, counts;
const palette = (v) =>
  "rgb(" + [234, 240, 247].map((a, i) => Math.round(a * (1 - v) + [49, 92, 219][i] * v)).join(",") + ")";
function selectRound(r, a) {
  if (r < 1 || r > T) return;
  round = r;
  $("error").textContent = "";
  counts = new Uint32Array(64);
  groups = Array.from({ length: K }, (_, g) => {
    const first = g * G,
      end = Math.min(N, first + G);
    let sum = 0,
      signal = 0,
      best = first;
    for (let i = first; i < end; i++) {
      counts[code(r, i)]++;
      sum += pos(r, i);
      signal += out(r, i);
      if (pos(r, i) > pos(r, best)) best = i;
    }
    return { first, end, sum: sum / (end - first), signal, best };
  });
  const top = groups.reduce((a, b) => (a.sum >= b.sum ? a : b));
  agent = a ?? top.best;
  drawSummary();
  drawGroups();
  drawList();
  drawAgent();
}
function drawGroups() {
  const g = Math.floor(agent / G),
    cur = groups[g],
    surface = $("groups");
  $("groupCount").textContent = fmt(K) + " groups";
  $("maxShift").textContent = maxShift.toFixed(1);
  surface.style.gridTemplateColumns = "repeat(" + Math.min(12, Math.ceil(Math.sqrt(K))) + ",1fr)";
  surface.dataset.small = K < 25;
  surface.replaceChildren(
    ...groups.map(({ first, end, sum, best }, i) => {
      const label = "Group " + i + " · IDs " + first + "–" + (end - 1) + " · mean shift " + sum.toFixed(3);
      const b = pressed(
        button(
          "",
          () => {
            stop();
            selectRound(round, best);
          },
          "group",
          label,
        ),
        g === i,
      );
      b.style.background = palette(sum / maxShift);
      return b;
    }),
  );
  $("selectedGroup").textContent = "Group " + pad(g);
  $("groupActivity").textContent = cur.signal + " / " + (cur.end - cur.first) + " active";
  $("bounds").textContent = aid(cur.first) + "–" + aid(cur.end - 1) + " · Shift " + cur.sum.toFixed(2);
}
function drawList() {
  const group = groups[Math.floor(agent / G)],
    rows = [];
  for (let i = group.first; i < group.end; i++) rows.push(i);
  rows.sort((a, b) => pos(round, b) - pos(round, a) || a - b);
  const holder = $("list");
  holder.replaceChildren(
    ...rows.map((i) => {
      const b = pressed(
        button(
          "",
          () => {
            stop();
            selectRound(round, i);
          },
          "entry",
          "Inspect agent " + i,
        ),
        agent === i,
      );
      const score = el("span", undefined, "score"),
        bar = el("i");
      bar.style.width = (45 * pos(round, i)) / maxShift + "%";
      score.append(bar, el("span", pos(round, i).toFixed(2)));
      b.append(el("span", aid(i)), score, el("span", out(round, i)));
      return b;
    }),
  );
  const selected = holder.querySelector("[aria-pressed=true]");
  holder.scrollTop =
    selected.getBoundingClientRect().top - holder.getBoundingClientRect().top + holder.scrollTop - 40;
}
function node(r, i) {
  const b = button(
    "",
    () => {
      stop();
      selectRound(r, i);
    },
    "node",
    "Follow " + aid(i) + " in round " + r,
  );
  b.append(el("span", aid(i)), el("b", out(r, i)));
  return b;
}
function drawAgent() {
  const i = agent,
    r = round,
    ix = (r - 1) * N + i,
    k = codes[ix];
  $("selectedAgent").textContent = "Agent " + pad(i, 5);
  $("traceId").textContent = "R" + pad(r) + "-" + aid(i);
  $("raw").textContent =
    "Rank " +
    (i % M.world) +
    " · " +
    (bit(retained, ix) ? "Raw tensors retained" : "Summary retained") +
    " · " +
    (r === S.round && i === S.agent ? "First shift" : "Replay verified");
  const left = el("div"),
    right = el("div");
  if (r > 1) left.append(node(r - 1, Math.floor(i / 2)), node(r - 1, Math.floor((i + N) / 2)));
  else left.textContent = "Start";
  if (r < T) right.append(node(r + 1, (i * 2) % N), node(r + 1, (i * 2 + 1) % N));
  else right.textContent = "End";
  $("links").replaceChildren(
    left,
    el("span", "→"),
    el("strong", aid(i) + " · " + out(r, i), "focus mono"),
    el("span", "→"),
    right,
  );
  $("bits").textContent = "Observed " + out(r, i) + " · Patched " + other(r, i);
  $("tokens").replaceChildren(
    ...F.tokens[k].map((v, j) => {
      const b = el("div", ["Marker", "Left", "Right", "Pulse", "Read"][j], "tok" + (v === 1 ? " on" : ""));
      b.append(el("b", v));
      return b;
    }),
  );
  const residual = F.residual[k][layer],
    ref = F.residual[code(1, i)][layer];
  feature = residual.reduce(
    (a, x, j) => (Math.abs(x - ref[j]) > Math.abs(residual[a] - ref[a]) ? j : a),
    0,
  );
  drawLayer();
}
function drawLayer() {
  const k = code(round, agent);
  segment("layers", M.layers.length, "L", layer, (i) => {
    layer = i;
    drawLayer();
  });
  segment("heads", M.heads, "H", head, (i) => {
    head = i;
    drawLayer();
  });
  $("z").textContent = "‖z‖ " + F.heads[k][layer][head].toFixed(3);
  $("attention").replaceChildren(
    ...F.attention[k][layer][head].map((v) => {
      const box = el("div", Math.round(100 * v) + "%", "attn");
      box.title = (100 * v).toFixed(3) + "%";
      const i = el("i");
      i.style.height = 1 + v * 32 + "px";
      box.append(i);
      return box;
    }),
  );
  const residual = F.residual[k][layer],
    peak = Math.max(1e-9, ...residual.map(Math.abs));
  $("dims").replaceChildren(
    ...residual.map((v, j) => {
      let b = button(
        "",
        () => {
          feature = j;
          drawFeature();
        },
        null,
        "Coordinate " + j + " · " + num(v),
      );
      b.style.background =
        "rgba(" + (v < 0 ? "237,128,68" : "43,85,213") + "," + (0.13 + (0.87 * Math.abs(v)) / peak) + ")";
      return b;
    }),
  );
  drawFeature();
}
function drawFeature() {
  const k = code(round, agent),
    vals = F.residual.map((v) => v[layer][feature]),
    value = vals[k];
  $("feature").textContent =
    "d" + feature + " = " + num(value) + "  ·  Δ " + num(value - vals[code(1, agent)]);
  [...$("dims").children].forEach((b, i) => pressed(b, i === feature));
  const present = vals.filter((v, i) => counts[i]),
    lo = Math.min(...present),
    hi = Math.max(...present);
  const idx = (v) => (lo === hi ? 10 : Math.min(19, Math.floor((20 * (v - lo)) / (hi - lo))));
  const bins = Array(20).fill(0);
  let mu = 0,
    variance = 0;
  vals.forEach((v, i) => {
    if (counts[i]) {
      mu += (v * counts[i]) / N;
      bins[idx(v)] += counts[i];
    }
  });
  vals.forEach((v, i) => {
    variance += ((v - mu) ** 2 * counts[i]) / N;
  });
  const top = Math.max(...bins);
  $("featureDist").replaceChildren(
    ...bins.map((n, j) => {
      const b = el("i");
      b.title = fmt(n) + " agents";
      b.style.height = (n ? Math.max(2, (n * 33) / top) : 1) + "px";
      if (j === idx(value)) b.className = "current";
      return b;
    }),
  );
  $("moments").textContent = "Mean " + num(mu) + " · SD " + Math.sqrt(variance).toFixed(3);
}
function showHead(index) {
  const h = P.cases[index];
  [...$("patchheads").children].forEach((b, i) => pressed(b, i === index));
  $("patchdetails").replaceChildren(
    el("h3", "Layer " + h.layer + " · Head " + h.head),
    el(
      "p",
      "The quiet donor flipped " +
        h.flips +
        " of 8 outputs. Setting the same head to zero flipped " +
        h.zero_flips +
        " of 8. The highlighted marker belongs to this run.",
    ),
    table(
      ["Marker", "Observed", "Donor", "Zeroed"],
      P.markers.map((m, i) => [m, num(P.margins[i]), num(h.donor_margins[i]), num(h.zero_margins[i])]),
      P.marker - 4,
    ),
    el(
      "p",
      "Entries show logit margins. Choosing another head here only changes this table. The flow comparison uses L" +
        P.layer +
        " H" +
        P.head +
        ".",
    ),
  );
}
function drawPatch() {
  const end = Q[T - 1],
    name = "L" + P.layer + " H" + P.head;
  $("patchSubtitle").textContent = aid(S.agent) + " · Round " + S.round + " · " + name + " · Final token";
  $("impact").textContent =
    "By round " +
    T +
    ", " +
    fmt(end.observed) +
    " agents sent a 1 in the original run and " +
    fmt(end.patched) +
    " in the patched run.";
  $("explain").textContent =
    "We patched the source agent once. Rerunning later rounds changed " +
    fmt(R.downstream_changed_events) +
    " decisions across " +
    fmt(R.downstream_distinct_agents) +
    " distinct agents.";
  Q.forEach((q) => {
    const b = button(
      "",
      () => {
        changePage("explorer");
        selectRound(q.round);
      },
      null,
      "Round " + q.round + " · " + q.observed + " observed, " + q.patched + " patched",
    );
    [q.observed, q.patched].forEach((v) => {
      let i = el("i");
      i.style.height = (v * 100) / N + "%";
      if (!v) i.style.opacity = 0.53;
      b.append(i);
    });
    if (T <= 18 || q.round % Math.ceil(T / 16) === 0) b.append(el("span", pad(q.round)));
    $("timebars").append(b);
  });
  $("patchText").textContent =
    "We replaced " +
    name +
    " at the readout position with the same head’s activation from a matched input with the pulse off. Both inputs used marker " +
    P.marker +
    ". All other inputs stayed fixed.";
  $("patchTable").append(
    table(
      ["Condition", "Margin", "Output"],
      [
        ["Observed", num(P.original_margin), P.original],
        ["Self patch", num(P.original_margin), P.original],
        ["Zero head", num(P.zero_margin), P.zero],
        ["Quiet donor", num(P.donor_margin), P.patched],
      ],
      3,
    ),
  );
  $("marginNote").textContent =
    "Margin is the logit for 1 minus the logit for 0. All 12 logits are considered when choosing the output. The self patch checks that reinserting the original activation leaves the result unchanged.";
  R.first_receivers.forEach((i) => {
    const b = button(
      aid(i) + "   ·   " + out(S.round + 1, i) + " → " + other(S.round + 1, i),
      () => {
        changePage("explorer");
        selectRound(S.round + 1, i);
      },
      "btn",
    );
    b.style.margin = "4px 5px 4px 0";
    $("recipients").append(b);
  });
  if (!R.first_receivers.length) $("recipients").textContent = "No subsequent round in this run.";
  P.cases.forEach((c, i) => {
    const b = button("L" + c.layer + " H" + c.head, () => showHead(i));
    b.append(el("b", c.flips + "/8"));
    $("patchheads").append(b);
  });
  showHead(P.layer * M.heads + P.head);
}
function notes() {
  const c = R.checks;
  $("locateNote").textContent =
    "In round " +
    S.round +
    ", group " +
    S.group +
    " had the largest mean shift, " +
    S.group_mean.toFixed(3) +
    ". Within it, " +
    aid(S.agent) +
    " shifted by " +
    S.distance.toFixed(3) +
    ". We compared the result against the injected signal only after ranking the groups and agents.";
  $("verification").textContent =
    "The verifier checked all " +
    fmt(c.links) +
    " links and " +
    fmt(c.spans) +
    " decisions against the routing and relay rules. It retained full selected tensors for " +
    fmt(c.retained) +
    " decisions. For compact inspection we replayed all 64 inputs, including attention patterns. Across all recorded summaries the largest absolute difference from replay was " +
    R.max_profile_error.toExponential(2) +
    ".";
  $("params").append(
    table(
      ["Field", "Value"],
      [
        ["Model", M.model_id.slice(0, 22) + "…"],
        ["TransformerLens", M.versions["transformer-lens"]],
        ["PyTorch", M.versions.torch],
        ["Capture", M.world + " worker(s) · " + M.backend + " · " + M.device],
        ["Layers and heads", M.layers.length + " layers · " + M.heads + " heads per layer"],
        ["Forward rows", fmt(c.spans) + " observed · " + fmt(R.downstream_forwards) + " downstream replay"],
        ["Raw budget per rank", fmt(M.raw_byte_limit_per_rank) + " bytes"],
        ["Activation hook", P.hook],
        ["Max moment error", c.max_moment_error.toExponential(2)],
      ],
    ),
  );
}
drawFlow();
selectRound(round);
drawPatch();
notes();
