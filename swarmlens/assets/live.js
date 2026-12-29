const phases = new Map();
let rows, round = 1, agent = 0, following = true, received = 0, done = false;
const value = (r, i) => rows[r - 1].values[i];
const relay = () => !!rows[0].bits;

function select(r, id = agent) {
  following = false;
  round = r;
  agent = id;
  inspect();
}

function showPhase(name) {
  $("phase").value = name;
  rows = phases.get(name);
  if (following || round > rows.length) round = rows.length;
  const { agents: n, rounds: total } = rows[0];
  if (agent >= n) agent = 0;
  $("meta").textContent = name + " · " + fmt(n) + " agents · " + total + " rounds";
  $("progress").textContent = rows.length + " / " + total + " complete";
  $("population").textContent = fmt(n);
  $("decisions").textContent = fmt(rows.length * n);
  $("legend").hidden = !relay();
  $("relayNote").hidden = !relay();
  $("flow").classList.toggle("bars", !relay());
  if (relay()) {
    $("mapTitle").textContent = "Message flow";
    drawFlow(n, total, rows, value, select);
  } else {
    const target = rows[0].tracked_output;
    $("mapTitle").textContent = target === undefined ? "Distinct outputs by round" : "Agents choosing " + target;
    $("graphLabel").textContent = "Select a round to inspect";
    const max = target === undefined ? Math.max(...rows.map((row) => row.observed)) : n;
    $("flow").style.minWidth = Math.max(270, total * 26) + "px";
    $("flow").replaceChildren(...Array.from({ length: total }, (_, i) => {
      const label = "Round " + (i + 1) + (rows[i] ? " · " + fmt(rows[i].observed) : " pending");
      const b = button(pad(i + 1), () => select(i + 1), "round", label);
      b.disabled = i >= rows.length;
      b.style.setProperty("--height", 80 * (rows[i]?.observed || 0) / max + "%");
      return b;
    }));
  }
  inspect();
}

function inspect() {
  const row = rows[round - 1], n = row.agents;
  const target = relay() ? 1 : row.tracked_output;
  const tracking = target !== undefined;
  $("follow").hidden = done || following;
  $("roundTitle").textContent = "Round " + pad(round);
  $("prev").disabled = round === 1;
  $("next").disabled = round === rows.length;
  document.querySelectorAll(".round").forEach((b, i) => pressed(b, i === round - 1));
  $("active").textContent = fmt(row.observed);
  $("rate").textContent = tracking ? pct(row.observed / n) : "";
  $("count").textContent = relay() ? "Agents sending a 1" : tracking ? "Agents choosing " + target : "Distinct output IDs";
  $("metrics").replaceChildren();
  $("metrics").hidden = !Object.keys(row.metrics).length;
  for (const [label, x] of Object.entries(row.metrics)) {
    const item = el("div");
    const field = el("dd", typeof x === "number" ? fmt(x) : x);
    if (label === "Top agent" && Number.isInteger(x) && x >= 0 && x < n) {
      field.replaceChildren(button(aid(x) + " →", () => select(round, x), "agentLink", "Inspect " + aid(x)));
    }
    item.append(el("dt", label), field);
    $("metrics").append(item);
  }
  const group = Math.floor(agent / 100);
  $("groupName").textContent = "Group " + pad(group);
  $("key").textContent = tracking ? "Darker groups have more agents choosing " + target + "." : "Darker groups have more distinct outputs.";
  $("groups").replaceChildren();
  for (let i = 0; i < n; i += 100) {
    const part = row.values.slice(i, i + 100);
    const count = tracking ? part.filter(x => x === target).length : new Set(part).size;
    const label = "Group " + i / 100 + " · " + count + (tracking ? " choosing " + target : " distinct outputs");
    const b = button("", () => select(round, i), "group", label);
    b.style.background = "rgba(43,85,213," + (0.08 + 0.92 * Math.sqrt(count / part.length)) + ")";
    $("groups").append(pressed(b, group === i / 100));
  }
  const start = group * 100, end = Math.min(n, start + 100);
  $("range").textContent = "Agents " + pad(start, 5) + "–" + pad(end - 1, 5);
  $("tiles").replaceChildren();
  for (let i = start; i < end; i++) {
    const output = row.values[i], label = aid(i) + " · Output " + output;
    const b = button(pad(i % 100), () => select(round, i), output === target ? "on" : "", label);
    $("tiles").append(pressed(b, i === agent));
  }
  $("agentTitle").textContent = aid(agent) + " · Output " + row.values[agent];
  $("history").replaceChildren(...rows.map(({values}, i) =>
    pressed(button(values[agent], () => select(i + 1), "", "Round " + (i + 1)), i + 1 === round)
  ));
  $("actions").replaceChildren();
  if (relay() && round < rows.length) {
    for (const slot of [0, 1]) {
      const child = (2 * agent + slot) % n;
      $("actions").append(button("To " + aid(child) + " →", () => select(round + 1, child), "btn"));
    }
  }
  $("error").textContent = "";
}

$("find").onsubmit = (e) => {
  e.preventDefault();
  const id = $("agentId").value.trim().replace(/^A/i, "");
  if (!/^\d+$/.test(id) || +id >= rows[0].agents) {
    $("error").textContent = "Use ID 0–" + (rows[0].agents - 1);
    return;
  }
  select(round, +id);
  $("agentId").value = "";
};
$("prev").onclick = () => select(round - 1);
$("next").onclick = () => select(round + 1);
$("follow").onclick = () => {
  following = true;
  showPhase(Array.from(phases.keys()).at(-1));
};
$("phase").onchange = () => {
  following = false;
  round = phases.get($("phase").value).length;
  showPhase($("phase").value);
};

function update(data) {
  done = data.done;
  $("title").textContent = data.title;
  const started = received > 0 || data.frames.length > 0;
  $("status").textContent = started && data.status === "Starting" ? "Live" : data.status;
  for (const frame of data.frames) {
    if (frame.bits) {
      const bits = decode(frame.bits);
      frame.values = Uint8Array.from({length: frame.agents}, (_, i) => bit(bits, i));
    }
    if (!phases.has(frame.phase)) {
      phases.set(frame.phase, []);
      $("phase").add(new Option(frame.phase, frame.phase));
    }
    phases.get(frame.phase).push(frame);
    received++;
  }
  $("phase").hidden = phases.size < 2;
  $("waiting").hidden = received > 0;
  if (!started && data.status.startsWith("Checking")) $("waiting").textContent = "Preparing your report…";
  $("dashboard").hidden = !received;
  if (received && (data.frames.length || done)) {
    showPhase(following ? Array.from(phases.keys()).at(-1) : $("phase").value);
  } else if (!received && done) {
    $("waiting").textContent = "No completed rounds.";
  }
}

async function poll() {
  try {
    const response = await fetch("updates/" + received, {cache: "no-store"});
    if (!response.ok) throw new Error("Disconnected");
    if (response.headers.get("Content-Type").startsWith("text/plain")) {
      const url = URL.createObjectURL(new Blob([await response.text()], {type: "text/html;charset=utf-8"}));
      done = true;
      $("status").textContent = "Complete";
      $("follow").hidden = true;
      $("report").hidden = false;
      $("report").onclick = () => location.replace(url);
      if (following) $("report").click();
      return;
    }
    update(await response.json());
    if (!done) setTimeout(poll, 300);
  } catch {
    $("status").textContent = "Disconnected · Check the terminal for results";
  }
}
update(JSON.parse($("record").textContent));
if (!done) poll();
