const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);
}

let catalog = [];
let byId = new Map();
let game = null;
let userSide = "blue";
let mode = "single";
let busy = false;
let query = "";

const els = {
  blueBans: $("blueBans"),
  bluePicks: $("bluePicks"),
  redBans: $("redBans"),
  redPicks: $("redPicks"),
  blueTag: $("blueTag"),
  redTag: $("redTag"),
  phase: $("phase"),
  step: $("step"),
  grid: $("heroGrid"),
  search: $("search"),
  count: $("resultCount"),
  suggestions: $("suggestions"),
  suggestHint: $("suggestHint"),
  log: $("agentLog"),
  evaluation: $("evaluation"),
  error: $("error"),
  newGame: $("newGame"),
  sideToggle: $("sideToggle"),
  modeToggle: $("modeToggle"),
  seriesBar: $("seriesBar"),
  lineupPanel: $("lineupPanel"),
  blueLineup: $("blueLineup"),
  redLineup: $("redLineup"),
  applyLineup: $("applyLineup"),
  lineupHint: $("lineupHint"),
  sideChoice: $("sideChoice"),
  sideChoiceHint: $("sideChoiceHint"),
};

async function api(path, body) {
  const res = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function setError(message) {
  els.error.textContent = message || "";
}

function chip(item) {
  const el = document.createElement("span");
  el.className = "chip";
  el.innerHTML = `<span>${item.hero}</span><span class="role">${item.role}</span>`;
  return el;
}

function renderTeam(prefix, data, hidden) {
  const bans = els[`${prefix}Bans`];
  const picks = els[`${prefix}Picks`];
  bans.innerHTML = "";
  picks.innerHTML = "";
  if (hidden) {
    picks.innerHTML = '<span class="hidden-note">盲选隐藏（结束后揭示）</span>';
    bans.innerHTML = '<span class="muted">—</span>';
    return;
  }
  if (!data.bans.length) bans.innerHTML = '<span class="muted">—</span>';
  if (!data.picks.length) picks.innerHTML = '<span class="muted">—</span>';
  data.bans.forEach((item) => bans.appendChild(chip(item)));
  data.picks.forEach((item) => picks.appendChild(chip(item)));
}

function usedSet() {
  const used = new Set();
  if (!game) return used;
  for (const side of ["blue", "red"]) {
    for (const item of game[side].picks) used.add(item.hero_id);
    for (const item of game[side].bans) used.add(item.hero_id);
  }
  return used;
}

function renderSeries() {
  if (!game || game.mode !== "bo7") {
    els.seriesBar.hidden = true;
    return;
  }
  els.seriesBar.hidden = false;
  const score = game.score || { user: 0, agent: 0 };
  const side = game.user_side
    ? `你${game.user_side === "blue" ? "蓝方" : "红方"}`
    : "系列赛结束";
  const last = game.last_result
    ? `上局：${game.last_result.winner === "user" ? "你" : "Agent"} 胜`
    : "BO7";
  const blind = game.blind && !game.blind_reveal ? '<span class="blind"> · 盲选中</span>' : "";
  const title = game.series_over
    ? `系列赛结束 · ${game.series_winner === "user" ? "你" : "Agent"} 获胜`
    : `第 ${game.game_index} 局 · ${side}${blind}`;
  els.seriesBar.innerHTML = `
    <div><div>${title}</div><div class="sub">${last}</div></div>
    <div class="score">${score.user} : ${score.agent}</div>
  `;
}

function renderStatus() {
  if (!game) return;
  if (game.mode === "bo7" && game.series_over) {
    els.phase.textContent = "系列赛结束";
    els.step.textContent = `${game.score.user} : ${game.score.agent}`;
    return;
  }
  if (game.done) {
    els.phase.textContent = "BP 完成";
    els.step.textContent = `${game.n_steps} / ${game.n_steps}`;
    return;
  }
  if (game.side_choice) {
    els.phase.textContent = "选择下一局边";
    els.step.textContent = game.side_choice.team === "user"
      ? "你是选边方"
      : "Agent 选边中";
    return;
  }
  const yours = game.turn === game.user_side;
  const sideName = game.turn === "blue" ? "蓝方" : "红方";
  const actionName = game.action === "ban" ? "Ban" : "Pick";
  const blindName = game.blind ? " · 盲选" : "";
  els.phase.textContent = yours ? `你的回合 · ${actionName}${blindName}` : `Agent 回合 · ${actionName}${blindName}`;
  const gameLabel = game.mode === "bo7" ? `第 ${game.game_index} 局 · ` : "";
  els.step.textContent = `${gameLabel}${sideName} · ${game.step + 1} / ${game.n_steps}`;
}

function renderGrid() {
  if (!game) return;
  const used = usedSet();
  const legal = new Set(game.legal);
  const q = query.trim().toLowerCase();
  const filtered = catalog.filter((h) => {
    if (!q) return true;
    return h.hero.toLowerCase().includes(q) || h.role.toLowerCase().includes(q);
  });
  els.grid.innerHTML = "";
  els.count.textContent = `${filtered.length} / ${catalog.length}`;
  const frag = document.createDocumentFragment();
  for (const hero of filtered) {
    const btn = document.createElement("button");
    btn.className = "hero";
    const isLegal = legal.has(hero.hero_id);
    const isUsed = used.has(hero.hero_id);
    if (isUsed) btn.classList.add("used");
    if (isLegal && !game.done) btn.classList.add("legal-now");
    btn.disabled = !isLegal || game.done || busy || game.turn !== game.user_side;
    btn.innerHTML = `
      <div class="name">${hero.hero}</div>
      <div class="meta"><span>${hero.role}</span><span>P ${(hero.pick * 100).toFixed(0)}</span></div>
    `;
    btn.title = `${hero.hero} · ${hero.role}`;
    btn.addEventListener("click", () => play(hero.hero_id));
    frag.appendChild(btn);
  }
  els.grid.appendChild(frag);
}

function renderSuggestions() {
  els.suggestions.innerHTML = "";
  if (!game || game.done || !game.suggestions.length) {
    els.suggestHint.textContent = game && game.done ? "本局结束" : "暂无";
    return;
  }
  els.suggestHint.textContent = game.turn === game.user_side ? "给你的 Top-3" : "Agent Top-3";
  const maxProb = Math.max(...game.suggestions.map((s) => s.prob), 1e-6);
  for (const s of game.suggestions) {
    const card = document.createElement("div");
    card.className = "suggest-card";
    const reason = s.reason;
    const reasonHtml = reason && reason.headline
      ? `<details class="reason">
           <summary>${escapeHtml(reason.headline)}</summary>
           <div class="reason-detail">${escapeHtml(reason.detail)}</div>
         </details>`
      : "";
    card.innerHTML = `
      <div class="hero-name">${escapeHtml(s.hero)}</div>
      <div class="role">${escapeHtml(s.role)}</div>
      <div class="bar"><i style="width:${Math.max(4, (s.prob / maxProb) * 100).toFixed(1)}%"></i></div>
      <div class="prob">${(s.prob * 100).toFixed(1)}%</div>
      ${reasonHtml}
    `;
    card.addEventListener("click", () => play(s.hero_id));
    const details = card.querySelector("details.reason");
    if (details) details.addEventListener("click", (event) => event.stopPropagation());
    els.suggestions.appendChild(card);
  }
}

function renderLog() {
  if (game && game.mode === "bo7" && game.blind && !game.blind_reveal) {
    els.log.textContent = "巅峰对决：双方同时盲选，BP 结束后揭示。";
    return;
  }
  if (!game || !game.agent_actions.length) {
    els.log.textContent = "Agent 尚未行动";
    return;
  }
  const names = { blue: "蓝方", red: "红方" };
  els.log.innerHTML = game.agent_actions
    .map((a) => `${names[a.side]} ${a.kind === "ban" ? "Ban" : "Pick"} · <strong>${a.hero}</strong>`)
    .join("　→　");
}

function renderEvaluation() {
  if (!game || !game.evaluation) {
    els.evaluation.textContent = "";
    return;
  }
  const e = game.evaluation;
  const sign = e.value_margin_blue >= 0 ? "+" : "";
  els.evaluation.textContent =
    `阵容价值差（蓝-红）${sign}${e.value_margin_blue.toFixed(3)} · ` +
    `分路覆盖 蓝 ${e.coverage_blue.toFixed(2)} / 红 ${e.coverage_red.toFixed(2)}`;
}

function renderSideChoice() {
  const sc = game && game.side_choice;
  if (!sc) {
    els.sideChoice.hidden = true;
    return;
  }
  els.sideChoice.hidden = false;
  const mine = sc.team === "user";
  els.sideChoiceHint.textContent = mine
    ? (sc.kind === "game7" ? "你属于先到 3 的队伍，选择巅峰对决红/蓝" : "你是上一局败方，选择下一局红/蓝")
    : "Agent 正在选择下一局边";
  [...els.sideChoice.querySelectorAll("button")].forEach((b) => {
    b.disabled = !mine;
  });
}

async function chooseSide(side) {
  try {
    game = await api("/api/side", { side });
    render();
  } catch (err) {
    setError(err.message);
  }
}

function render() {
  if (!game) return;
  renderSeries();
  const userIsBlue = game.user_side === "blue";
  els.blueTag.textContent = game.user_side ? (userIsBlue ? "你" : "Agent") : "—";
  els.redTag.textContent = game.user_side ? (userIsBlue ? "Agent" : "你") : "—";
  const hidden = new Set(game.hidden_sides || []);
  renderTeam("blue", game.blue, hidden.has("blue"));
  renderTeam("red", game.red, hidden.has("red"));
  renderSideChoice();
  renderStatus();
  renderGrid();
  renderSuggestions();
  renderLog();
  renderEvaluation();
}

async function play(heroId) {
  if (busy || !game || game.done || game.turn !== game.user_side) return;
  busy = true;
  setError("");
  try {
    game = await api("/api/action", { hero_id: heroId });
    render();
  } catch (err) {
    setError(err.message);
  } finally {
    busy = false;
    render();
  }
}

async function newGame(side = userSide, nextMode = mode) {
  if (busy) return;
  busy = true;
  setError("");
  userSide = side;
  mode = nextMode;
  try {
    game = await api("/api/new", { side, mode });
    render();
  } catch (err) {
    setError(err.message);
  } finally {
    busy = false;
    render();
  }
}

async function loadLineup() {
  try {
    const data = await api("/api/lineup");
    if (!data.available) return;
    els.lineupPanel.hidden = false;
    els.blueLineup.value = (data.blue || []).join(", ");
    els.redLineup.value = (data.red || []).join(", ");
    els.lineupHint.textContent = `可选选手 ${data.players.length} 人`;
  } catch (err) {
    els.lineupHint.textContent = err.message;
  }
}

async function applyLineup() {
  const split = (s) => s.split(/[,，\s]+/).map((x) => x.trim()).filter(Boolean).slice(0, 5);
  const blue = split(els.blueLineup.value);
  const red = split(els.redLineup.value);
  if (blue.length !== 5 || red.length !== 5) {
    els.lineupHint.textContent = "双方各需要 5 个选手名";
    return;
  }
  try {
    game = await api("/api/lineup", { blue, red });
    render();
    els.lineupHint.textContent = "已应用，下一次推荐使用该阵容";
  } catch (err) {
    els.lineupHint.textContent = err.message;
  }
}

function bind() {
  els.newGame.addEventListener("click", () => newGame(userSide, mode));
  els.applyLineup.addEventListener("click", applyLineup);
  els.sideChoice.addEventListener("click", (event) => {
    const btn = event.target.closest("button[data-side]");
    if (btn) chooseSide(btn.dataset.side);
  });
  els.modeToggle.addEventListener("click", (event) => {
    const btn = event.target.closest("button[data-mode]");
    if (!btn) return;
    mode = btn.dataset.mode;
    [...els.modeToggle.querySelectorAll("button")].forEach((b) =>
      b.classList.toggle("active", b.dataset.mode === mode)
    );
    newGame(userSide, mode);
  });
  els.sideToggle.addEventListener("click", (event) => {
    const btn = event.target.closest("button[data-side]");
    if (!btn) return;
    userSide = btn.dataset.side;
    [...els.sideToggle.querySelectorAll("button")].forEach((b) =>
      b.classList.toggle("active", b.dataset.side === userSide)
    );
    newGame(userSide);
  });
  let timer = null;
  els.search.addEventListener("input", (event) => {
    query = event.target.value;
    clearTimeout(timer);
    timer = setTimeout(renderGrid, 80);
  });
}

async function boot() {
  bind();
  try {
    const data = await api("/api/catalog");
    catalog = data.heroes;
    byId = new Map(catalog.map((h) => [h.hero_id, h]));
    await newGame("blue", "single");
    await loadLineup();
  } catch (err) {
    setError(`加载失败：${err.message}`);
  }
}

boot();
