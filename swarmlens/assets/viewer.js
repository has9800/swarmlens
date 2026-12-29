"use strict";
const $ = (id) => document.getElementById(id);
const payload = JSON.parse($("data").textContent);
const { meta: m, steps, checks } = payload,
  n = m.agents,
  relay = m.experiment.kind === "relay";
const number = (x) => x.toLocaleString("en-US");
const fixed = (x, d = 3) => Number(x).toFixed(d);
const padded = (x, k = 2) => String(x).padStart(k, "0");
const agentName = (x) => "A" + padded(x, 5),
  roundName = (x) => "R" + padded(x + 1);
const traceName = (r, a) => roundName(r) + "-" + agentName(a);
const range = (i, j) => Array.from({ length: j - i }, (_, k) => k + i);
function elem(tag, txt, cls) {
  const e = document.createElement(tag);
  if (txt !== undefined) e.textContent = txt;
  if (cls) e.className = cls;
  return e;
}
function button(txt, fn, cls) {
  const b = elem("button", txt, cls);
  b.type = "button";
  b.onclick = fn;
  return b;
}
function option(id, text, value) {
  const o = elem("option", text);
  o.value = value;
  $(id).append(o);
}
function stat(id, items) {
  $(id).replaceChildren();
  for (const [name, value] of items) {
    const item = elem("span", name);
    item.append(elem("b", value));
    $(id).append(item);
  }
}
function info(title, text) {
  $("method").append(elem("h3", title), elem("p", text));
}
function hint(b, txt) {
  b.setAttribute("aria-label", txt);
  const box = $("tooltip");
  b.onpointerenter = (ev) => {
    if (ev.pointerType === "touch") return;
    box.hidden = false;
    box.textContent = txt;
    const bounds = b.getBoundingClientRect();
    box.style.left = Math.max(8, Math.min(innerWidth - box.offsetWidth - 8, bounds.left)) + "px";
    box.style.top =
      (bounds.top > box.offsetHeight + 12 ? bounds.top - box.offsetHeight - 7 : bounds.bottom + 7) + "px";
  };
  b.onpointerleave = b.onblur = b.onpointerdown = () => (box.hidden = true);
}
window.addEventListener("scroll", () => ($("tooltip").hidden = true), { passive: true });
const row = (r, i) => steps[r].rows[steps[r].ix[i]];
const all = range(0, n),
  big = n > 256,
  block = big ? Math.ceil(n / 100) : Math.min(16, Math.ceil(n / 4));
const groups = range(0, Math.ceil(n / block)).map((i) => range(i * block, Math.min(n, (i + 1) * block)));
const groupName = (g) => "G" + padded(g);
const groupLabel = (g) => groupName(g) + " · " + groups[g][0] + "–" + groups[g].at(-1);
const signals = steps.map((s, r) => all.filter((i) => row(r, i).output === 1).length);
const peak = Math.max(1, ...signals);
let round = Math.max(0, m.rounds - (big ? 3 : 2));
if (relay && m.rounds <= 3) round = m.rounds - 1;
if (!relay) round = m.rounds - 1;
let layer = m.layers.length - 1,
  cohort = -1,
  agent = 0,
  feature = 0,
  head = 0,
  page = 0;
let ranked = [],
  maxD = 0,
  filtered = [],
  mode = "head";
const pageSize = 7;
function dist(i) {
  return row(round, i).distance[layer];
}
function outgoing(r, a) {
  if (r === steps.length - 1) return [];
  const receivers = [];
  steps[r + 1].parents.forEach((links, i) =>
    links.forEach((id) => {
      if (id === a) receivers.push(i);
    }),
  );
  return receivers;
}
function active(i) {
  return row(round, i).output === 1;
}
function resetFilter() {
  cohort = -1;
  $("cohort").value = "-1";
  $("find").value = "";
  $("state").value = "all";
  page = 0;
}
function computeRanking() {
  ranked = [...all].sort((a, b) => dist(b) - dist(a) || a - b);
  maxD = Math.max(dist(ranked[0]), 1e-10);
}
function renderTimeline() {
  $("rounds").replaceChildren();
  for (let r = 0; r < m.rounds; r++) {
    const b = button("", () => chooseRound(r), r === round ? "active" : "");
    b.setAttribute("aria-pressed", r === round);
    const count = signals[r],
      h = elem("div", undefined, "barspace"),
      bar = elem("i");
    bar.style.height = (count / peak) * 100 + "%";
    h.append(bar);
    b.append(elem("b", number(count)), h, elem("span", roundName(r)));
    hint(b, "Round " + (r + 1) + " · " + number(count) + " agents sent token 1");
    $("rounds").append(b);
  }
  const box = $("rounds"),
    b = box.children[round];
  box.scrollLeft = b.offsetLeft - box.offsetLeft - (box.clientWidth - b.offsetWidth) / 2;
  $("active").textContent = number(signals[round]);
  $("denom").textContent = "/ " + number(n);
  $("roundLabel").textContent =
    "Round " + (round + 1) + " of " + m.rounds + " · " + fixed((signals[round] * 100) / n, 1) + "%";
}
function tint(p) {
  const stops = [
    [232, 238, 249],
    [184, 188, 244],
    [116, 106, 214],
    [64, 52, 166],
  ];
  const u = Math.min(3, Math.max(p * 3, 0)),
    q = Math.min(Math.floor(u), 2),
    t = u - q;
  return "rgb(" + stops[q].map((v, k) => Math.round(v * (1 - t) + t * stops[q + 1][k])).join(",") + ")";
}
function mapView() {
  const overview = big && cohort < 0,
    items = overview ? groups : cohort < 0 ? all : groups[cohort];
  const grid = $("matrix"),
    small = grid.clientWidth < 420;
  grid.replaceChildren();
  let cols = overview
    ? 10
    : Math.min(small ? 10 : 16, Math.ceil(Math.sqrt(items.length * (small ? 1 : 1.85))));
  if (!overview && items.length === 128) cols = small ? 8 : 16;
  if (items.length <= 16) cols = Math.min(8, items.length);
  if (items.length > 256) cols = small ? 12 : 20;
  grid.style.gridTemplateColumns = "repeat(" + cols + ",minmax(0,1fr))";
  $("mapNote").textContent = overview
    ? "Select a group to see its agents. Color shows mean distance from the swarm median."
    : "Each tile is one agent. Darker tiles are farther from this round’s median activation.";
  $("mapId").textContent = overview
    ? groups.length + " ID groups"
    : cohort < 0
      ? "Agent IDs"
      : groupLabel(cohort);
  $("dotKey").textContent = overview ? "Has output 1" : "Output 1";
  const matching = new Set(filtered);
  items.forEach((item, k) => {
    const ids = overview ? item : [item];
    const signal = ids.reduce((x, i) => x + Number(active(i)), 0);
    const value = ids.reduce((x, i) => x + dist(i), 0) / ids.length;
    const focus = ids.includes(agent);
    const color = value / maxD;
    const tb = overview ? groupName(k) : big ? String(item % block) : String(item);
    const b = button(
      tb,
      () => (overview ? chooseGroup(k) : chooseAgent(item, true)),
      "tile" +
        (overview ? " group" : "") +
        (focus ? " chosen" : "") +
        (!ids.some((i) => matching.has(i)) ? " dim" : ""),
    );
    b.setAttribute("aria-pressed", String(focus));
    b.style.background = tint(color);
    b.style.color = color > 0.56 ? "#fff" : "#27345b";
    if (!overview && items.length > 256) b.textContent = "";
    const label = overview
      ? groupLabel(k) + "\n" + signal + " of " + ids.length + " sent 1 · mean distance " + fixed(value)
      : agentName(item) + " · output " + row(round, item).output + "\nDistance " + fixed(value);
    hint(b, label);
    if (signal) b.append(elem("i", undefined, "dot"));
    grid.append(b);
  });
  $("mapCaption").textContent = overview
    ? "Groups of up to " + number(block) + " agents, ordered by ID."
    : big
      ? "Add the tile number to ID " + groups[cohort][0] + ". Select a tile to inspect."
      : "Select a tile to inspect its trace.";
  $("reset").hidden = cohort < 0 && !$("find").value && $("state").value === "all";
}
function applyFilter() {
  const term = $("find").value.toUpperCase().trim().replace(/^A/, ""),
    out = $("state").value;
  filtered = ranked.filter(
    (i) =>
      (cohort < 0 || Math.floor(i / block) === cohort) &&
      (!term || String(i).includes(term) || padded(i, 5) === term) &&
      (out === "all" || String(row(round, i).output) === out),
  );
}
function rankView() {
  const list = $("list");
  list.replaceChildren();
  const top = elem("div", undefined, "row heading");
  for (const key of ["Agent", "Distance", "Output", ""]) top.append(elem("span", key));
  list.append(top);
  page = Math.max(0, Math.min(page, Math.ceil(filtered.length / pageSize) - 1));
  const start = page * pageSize,
    shown = filtered.slice(start, start + pageSize);
  for (const i of shown) {
    const b = button("", () => chooseAgent(i, true), "row" + (agent === i ? " chosen" : ""));
    const cell = elem("span", undefined, "metric"),
      track = elem("span", undefined, "track"),
      fill = elem("i");
    fill.style.width = (100 * dist(i)) / maxD + "%";
    track.append(fill);
    cell.append(track, elem("span", fixed(dist(i), 2)));
    b.append(
      elem("span", agentName(i)),
      cell,
      elem("span", row(round, i).output, "token"),
      elem("span", "→"),
    );
    b.setAttribute("aria-label", "Inspect " + agentName(i));
    list.append(b);
  }
  if (!shown.length) list.append(elem("p", "No matching agents. Clear the filters to try again."));
  $("range").textContent = shown.length
    ? start + 1 + "–" + (start + shown.length) + " of " + number(filtered.length)
    : "0 matches";
  $("prev").disabled = page === 0;
  $("next").disabled = start + shown.length >= filtered.length;
}
function network() {
  const panel = $("network");
  panel.replaceChildren();
  const incoming = steps[round].parents[agent].filter((x) => x >= 0),
    sent = outgoing(round, agent);
  function column(ids, r, label) {
    const col = elem("div", undefined, "nodes");
    col.append(elem("small", label));
    if (!ids.length)
      col.append(elem("div", r < 0 ? "Start" : r >= steps.length ? "End" : "No links", "blank"));
    for (const i of ids.slice(0, 6)) {
      const bit = row(r, i).output;
      const b = button(agentName(i) + " · " + bit, () => jump(r, i), bit === 1 ? "on" : "");
      hint(b, "Follow " + traceName(r, i));
      col.append(b);
    }
    if (ids.length > 6) col.append(elem("small", "+" + (ids.length - 6) + " more"));
    return col;
  }
  function wire(ids, reverse) {
    const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    s.setAttribute("viewBox", "0 0 60 58");
    s.setAttribute("preserveAspectRatio", "none");
    const path = document.createElementNS(s.namespaceURI, "path");
    path.setAttribute(
      "d",
      !ids.length
        ? ""
        : ids.length === 1
          ? "M0 29 H60"
          : "M0 10 C30 10 22 29 60 29 M0 48 C30 48 22 29 60 29",
    );
    if (reverse) path.setAttribute("transform", "translate(60,0) scale(-1,1)");
    s.append(path);
    return s;
  }
  const cur = elem("div", undefined, "nodes");
  cur.append(
    elem("small", roundName(round)),
    elem("div", agentName(agent) + " · " + row(round, agent).output, "current"),
  );
  panel.append(
    column(incoming, round - 1, "Received from"),
    wire(incoming, false),
    cur,
    wire(sent, true),
    column(sent, round + 1, "Sent to"),
  );
  $("tokens").textContent =
    "Input [" + row(round, agent).tokens.join(", ") + "]  →  Output " + row(round, agent).output;
}
function residual() {
  const grid = $("vector"),
    x = row(round, agent).residual[layer];
  grid.replaceChildren();
  $("hook").textContent = "blocks." + m.layers[layer] + ".hook_resid_post";
  grid.style.gridTemplateColumns = "repeat(" + Math.min(16, x.length) + ",minmax(0,1fr))";
  const limit = x.reduce((a, b) => Math.max(a, Math.abs(b)), 1e-8);
  x.forEach((v, i) => {
    const b = button(
      "",
      () => {
        feature = i;
        mode = "feature";
        residual();
        heads();
      },
      feature === i ? "chosen" : "",
    );
    b.style.background =
      v < 0
        ? "rgba(100,83,198," + (0.1 + (0.9 * Math.abs(v)) / limit) + ")"
        : "rgba(15,154,137," + (0.1 + (0.9 * Math.abs(v)) / limit) + ")";
    hint(b, "Feature " + i + " · " + fixed(v, 5));
    grid.append(b);
  });
  stat("feature", [
    ["Feature " + feature, fixed(x[feature])],
    ["Mean", fixed(steps[round].mean[layer][feature])],
    ["Std. dev.", fixed(steps[round].std[layer][feature])],
  ]);
}
function heads() {
  const rec = row(round, agent),
    grid = $("heads");
  grid.replaceChildren();
  $("probeTag").textContent = m.probe_heads ? "Ablations recorded" : "Norms only";
  $("probeText").textContent = m.probe_heads
    ? "Change in the chosen token’s logit with each head switched off. Select a head to see the result."
    : "Each value is the final-position head output norm. Select a head to prepare a replay.";
  for (let j = 0; j < m.heads; j++) {
    const d = m.probe_heads ? rec.delta[layer][j] : rec.heads[layer][j];
    const b = button(
      "Head " + j,
      () => {
        head = j;
        mode = "head";
        heads();
      },
      j === head ? "chosen" : "",
    );
    b.append(elem("b", (d > 0 && m.probe_heads ? "+" : "") + fixed(d)));
    grid.append(b);
  }
  const norm = fixed(rec.heads[layer][head]);
  $("effect").textContent = m.probe_heads
    ? "Head " +
      head +
      " off · Output " +
      rec.output +
      " → " +
      rec.alternative[layer][head] +
      " · Logit " +
      fixed(rec.score) +
      " → " +
      fixed(rec.score + rec.delta[layer][head]) +
      " · Head norm " +
      norm
    : "Head " + head + " · Norm " + norm;
  $("copy").textContent = "Copy command";
  $("copy").hidden = !relay;
  $("command").hidden = !relay;
  const folder = big ? "examples/scale" : "examples/relay";
  $("command").textContent =
    "swarmlens replay " +
    folder +
    " --round " +
    (round + 1) +
    " --agent " +
    agent +
    " --layer " +
    m.layers[layer] +
    (mode === "head" ? " --head " + head : " --feature " + feature + " --value 0");
  $("hint").textContent = relay
    ? "Run in the project folder. Replace the example path for other runs. The command verifies the baseline before " +
      (mode === "head" ? "ablating the head." : "zeroing the selected feature.")
    : "Use replay() with your model and revision ID in Python.";
}
function inspector(fresh = true) {
  const rec = row(round, agent);
  if (fresh) {
    const maxIndex = (a) => a.reduce((best, x, i) => (Math.abs(x) > Math.abs(a[best]) ? i : best), 0);
    feature = maxIndex(rec.residual[layer].map((x, j) => x - steps[round].mean[layer][j]));
    head = maxIndex(m.probe_heads ? rec.delta[layer] : rec.heads[layer]);
    mode = "head";
  }
  $("span").textContent = traceName(round, agent);
  $("agent").textContent = "Agent " + padded(agent, 5);
  $("output").textContent = "Output " + rec.output;
  $("output").className = "tag" + (rec.output === 1 ? " on" : "");
  $("kept").textContent = steps[round].kept[agent] ? "Raw retained" : "Summary only";
  stat("details", [
    ["Distance", fixed(dist(agent))],
    ["Logit", fixed(rec.score)],
    ["Worker", agent % m.world],
    ["Group", groupName(Math.floor(agent / block))],
  ]);
  network();
  residual();
  heads();
}
function refresh(fresh = true) {
  $("tooltip").hidden = true;
  applyFilter();
  mapView();
  rankView();
  inspector(fresh);
}
function chooseRound(r) {
  round = r;
  resetFilter();
  computeRanking();
  agent = ranked[0];
  renderTimeline();
  refresh();
}
function chooseGroup(g) {
  resetFilter();
  cohort = g;
  $("cohort").value = g;
  if (g >= 0) agent = ranked.find((i) => Math.floor(i / block) === g);
  refresh();
}
function chooseAgent(i, scroll) {
  if (!filtered.includes(i)) resetFilter();
  agent = i;
  if (big) {
    cohort = Math.floor(i / block);
    $("cohort").value = cohort;
  }
  applyFilter();
  page = Math.max(0, Math.floor(filtered.indexOf(agent) / pageSize));
  refresh();
  if (scroll && matchMedia("(max-width:800px)").matches) $("inspector").scrollIntoView({ block: "start" });
}
function jump(r, i) {
  round = r;
  resetFilter();
  computeRanking();
  renderTimeline();
  chooseAgent(i, false);
}
function textDetails() {
  info(
    "Model",
    m.model_id + " · TransformerLens " + m.versions["transformer-lens"] + " · PyTorch " + m.versions.torch,
  );
  if (relay)
    info(
      "Controlled input",
      m.experiment.pulse < 0
        ? "No signal was injected. This is a control run."
        : "One signal was injected at " +
            traceName(1, m.experiment.pulse) +
            ". The trained transformer passes on a 1 if either inbox or its local input is 1. The five tokens are a marker, two inboxes, the local input and a readout marker. Each agent sends its greedy result to two recipients in the next round.",
    );
  info(
    "Collection",
    m.world +
      " " +
      m.device.toUpperCase() +
      " worker(s) · " +
      m.backend.toUpperCase() +
      " · " +
      number(checks.retained) +
      " of " +
      number(checks.spans) +
      " spans have full selected tensors on disk. All have final-position summaries. The browser shows recorded data only.",
  );
  info(
    "Reading the map",
    "Agents are grouped by contiguous ID ranges. Distance is the Euclidean norm of the difference from the coordinate-wise median residual vector at the same layer and round. Colors are relative to the largest agent distance in this view. The mint dots mean at least one output token is 1.",
  );
  info(
    "Reading the inspector",
    "The residual feature strip uses purple for negative and green for positive values. Statistics compare the selected coordinate with the full round. Head norms measure the length of hook_z at the last token. Logits are raw model scores.",
  );
  if (m.probe_heads)
    info(
      "Head tests",
      number(checks.probe_runs) +
        " individual head ablations were evaluated in batches. Each sets one head’s hook_z to zero at all positions. These tests rerun only the selected local decision. They do not establish downstream effects.",
    );
  info(
    "Verification",
    "Reconstructed summary statistics agree with recorded workers to within " +
      checks.max_moment_error.toExponential(2) +
      " in absolute value. " +
      (relay
        ? "Every delivered message and decision was checked against the relay task."
        : "Parent identities, shapes and summary statistics were checked."),
  );
}
$("about").onclick = () => $("dialog").showModal();
$("close").onclick = () => $("dialog").close();
$("prev").onclick = () => {
  page--;
  rankView();
};
$("next").onclick = () => {
  page++;
  rankView();
};
$("find").oninput = $("state").onchange = () => {
  page = 0;
  applyFilter();
  rankView();
  mapView();
};
$("reset").onclick = () => {
  resetFilter();
  refresh(false);
};
$("cohort").onchange = () => chooseGroup(+$("cohort").value);
$("layer").onchange = () => {
  layer = +$("layer").value;
  computeRanking();
  page = 0;
  refresh();
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("command").textContent);
    $("copy").textContent = "Copied";
  } catch {
    const r = document.createRange();
    r.selectNodeContents($("command"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(r);
    $("copy").textContent = "Text selected";
  }
};
$("save").onclick = () => {
  const j = {
    id: traceName(round, agent),
    agent,
    round: round + 1,
    rank: agent % m.world,
    model: m.model_id,
    parents: steps[round].parents[agent].filter((i) => i >= 0).map((i) => traceName(round - 1, i)),
    recipients: outgoing(round, agent).map((i) => traceName(round + 1, i)),
    raw_retained: !!steps[round].kept[agent],
    layers: m.layers,
    selected_layer: m.layers[layer],
    head,
    feature,
    ...row(round, agent),
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(j, null, 2)], { type: "application/json" }));
  const a = elem("a");
  a.href = url;
  a.download = j.id + ".json";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
};
$("title").textContent = relay ? "Signal propagation" : "Activation traces";
$("description").textContent = relay
  ? m.experiment.pulse < 0
    ? "Control run with no injected signal."
    : "Follow one signal from agent " +
      padded(m.experiment.pulse, 5) +
      " in round 2. Two recipients per sender explain the early doubling in this demo. Real swarms may behave differently."
  : "Explore recorded activations and message links from a custom model.";
$("backend").textContent =
  m.world +
  " " +
  m.device.toUpperCase() +
  " worker" +
  (m.world === 1 ? "" : "s") +
  " · " +
  m.backend.toUpperCase() +
  " · TransformerLens";
$("n").textContent = number(n);
$("spans").textContent = number(checks.spans);
$("edges").textContent = number(checks.links);
$("layers").textContent = m.layers.length;
m.layers.forEach((l, i) => option("layer", "Layer " + l, i));
$("layer").value = layer;
option("cohort", "All groups", -1);
groups.forEach((_, g) => option("cohort", groupLabel(g), g));
option("state", "All outputs", "all");
const values = [...new Set(steps.flatMap((s) => s.rows.map((z) => z.output)))].sort((a, b) => a - b);
values.forEach((x) => option("state", "Output " + x, x));
textDetails();
chooseRound(round);
let previousWidth = innerWidth;
addEventListener("resize", () => {
  if (innerWidth !== previousWidth) {
    previousWidth = innerWidth;
    mapView();
    renderTimeline();
  }
});
