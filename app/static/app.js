const $ = (id) => document.getElementById(id);
const auth = $("auth");
const landing = $("landing"), loading = $("loading"), viewer = $("viewer"), empty = $("empty");
const card = $("card");

let round = [], idx = 0, revealed = false, busy = false;
let difficulty = "";   // "", "easy", "medium", "hard"

/* ── auth ──────────────────────────────────────────────── */
let token = localStorage.getItem("fq_token") || "";
let mode = "login";   // or "signup"

function showAuth() {
  [landing, loading, viewer, empty].forEach((s) => (s.hidden = true));
  auth.hidden = false;
  $("username").focus();
}
function enterApp(username) {
  auth.hidden = true;
  $("whoami").textContent = username;
  $("whoami2").textContent = username;
  show(landing);
  $("topic").focus();
}
function setAuthMode(m) {
  mode = m;
  const signup = m === "signup";
  $("authTitle").innerHTML = signup ? "Create your <em>account</em>" : "Welcome <em>back</em>";
  $("authGo").textContent = signup ? "Sign up" : "Log in";
  $("authSwitchText").textContent = signup ? "Already have an account?" : "New here?";
  $("authToggle").textContent = signup ? "Log in" : "Create an account";
  $("password").autocomplete = signup ? "new-password" : "current-password";
  $("authErr").hidden = true;
}
$("authToggle").onclick = () => setAuthMode(mode === "login" ? "signup" : "login");

$("authForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const username = $("username").value.trim();
  const password = $("password").value;
  if (mode === "signup" && password.length < 8) return authError("Password must be at least 8 characters.");
  if (!username) return authError("Username can't be empty.");
  try {
    const res = await fetch(`/api/${mode === "signup" ? "signup" : "login"}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json();
    if (data.token) {
      token = data.token;
      localStorage.setItem("fq_token", token);
      localStorage.setItem("fq_user", data.username);
      $("password").value = "";
      enterApp(data.username);
    } else {
      authError(data.error || "Something went wrong.");
    }
  } catch (_) {
    authError("Network error — try again.");
  }
});
function authError(msg) { const e = $("authErr"); e.textContent = msg; e.hidden = false; }

$("logout").onclick = () => {
  token = "";
  localStorage.removeItem("fq_token");
  localStorage.removeItem("fq_user");
  reset();
  setAuthMode("login");
  showAuth();
};

/* ── fetch a round ─────────────────────────────────────── */
async function deal(topic, widen = false) {
  topic = topic.trim();
  if (!topic || busy) return;
  busy = true;
  show(loading);
  try {
    const res = await fetch(`/api/round?topic=${encodeURIComponent(topic)}&n=6&token=${encodeURIComponent(token)}${difficulty ? `&difficulty=${difficulty}` : ""}${widen ? "&widen=1" : ""}`);
    const data = await res.json();
    // let the deal animation breathe a touch
    await sleep(650);
    if (data.error === "auth") {              // token expired/invalid → re-login
      busy = false;
      return $("logout").onclick();
    }
    if (data.status === "exhausted") {         // played them all — ask, don't degrade
      showEmpty(data.message, () => deal(topic, true));
    } else if (data.message && !data.questions) {   // not a topic — chat reply
      showEmpty(data.message);
    } else {
      round = data.questions || [];
      if (!round.length) {
        showEmpty(`No round found for “${topic}”.`);
      } else {
        idx = 0;
        $("vtopic").textContent = data.status === "widened" ? `${topic} · related` : topic;
        $("hint").textContent = data.message || data.note || "space to reveal · → for next";
        show(viewer);
        render(0, true);
      }
    }
  } catch (e) {
    showEmpty(`No round found for “${topic}”.`);
  }
  busy = false;
}

/* onWiden: when set, show a "show related" button instead of just "try another" */
function showEmpty(msg, onWiden) {
  $("emptyMsg").textContent = msg;
  const w = $("emptyWiden");
  w.hidden = !onWiden;
  if (onWiden) w.onclick = () => { empty.hidden = true; onWiden(); };
  empty.hidden = false;
  loading.hidden = true;
  landing.hidden = true;
}

/* ── render a slide ────────────────────────────────────── */
function render(i, instant = false) {
  const q = round[i];
  const paint = () => {
    revealed = false;
    card.classList.remove("revealed");
    $("kicker").textContent = `Q${i + 1}`;
    const img = $("qimage");
    if (q.image) { img.src = q.image; img.hidden = false; }
    else { img.hidden = true; img.removeAttribute("src"); }
    $("qtext").textContent = q.question;
    $("atext").textContent = q.answer;
    $("counter").textContent = `${i + 1} / ${round.length}`;
    buildProgress(i);
    $("prev").disabled = i === 0;
    $("next").disabled = i === round.length - 1;
    card.classList.remove("out");
  };
  if (instant) return paint();
  card.classList.add("out");
  setTimeout(paint, 260);
}

function buildProgress(i) {
  const p = $("progress");
  p.innerHTML = "";
  round.forEach((_, k) => {
    const bar = document.createElement("i");
    if (k < i) bar.className = "done";
    else if (k === i) bar.className = "active";
    p.appendChild(bar);
  });
}

/* ── interactions ──────────────────────────────────────── */
function reveal() {
  if (revealed) return;
  revealed = true;
  card.classList.add("revealed");
}
function go(delta) {
  const n = idx + delta;
  if (n < 0 || n >= round.length) return;
  idx = n;
  render(idx);
}

$("reveal").onclick = reveal;
$("stage").onclick = (e) => { if (e.target.id !== "reveal") reveal(); };
$("next").onclick = () => go(1);
$("prev").onclick = () => go(-1);

document.addEventListener("keydown", (e) => {
  if (viewer.hidden) return;
  if (e.code === "Space") { e.preventDefault(); revealed ? go(1) : reveal(); }
  else if (e.code === "ArrowRight") go(1);
  else if (e.code === "ArrowLeft") go(-1);
  else if (e.code === "Enter") reveal();
});

/* ── landing / chips / back ────────────────────────────── */
$("ask").addEventListener("submit", (e) => { e.preventDefault(); deal($("topic").value); });
document.querySelectorAll(".chips button").forEach((b) =>
  b.addEventListener("click", () => { $("topic").value = b.dataset.t; deal(b.dataset.t); })
);
document.querySelectorAll("#difficulty button").forEach((b) =>
  b.addEventListener("click", () => {
    difficulty = b.dataset.d;
    document.querySelectorAll("#difficulty button").forEach((x) => x.classList.toggle("on", x === b));
  })
);
$("back").onclick = reset;
$("emptyBack").onclick = reset;

function reset() {
  round = []; idx = 0;
  viewer.hidden = true; empty.hidden = true; loading.hidden = true;
  landing.hidden = false;
  $("topic").value = "";
  $("topic").focus();
}

/* ── helpers ───────────────────────────────────────────── */
const creator = $("creator");
function show(el) { [landing, loading, viewer, empty, creator].forEach((s) => (s.hidden = s !== el)); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* ── Round Creator ─────────────────────────────────────── */
let boardTopics = ["bollywood", "cricket", "history", "food", "science", "geography"];
let perRound = 6;
const DIFF_WORD = { easy: "easy", medium: "medium", hard: "hard", unrated: "—" };

$("toCreator").onclick = () => { show(creator); renderBoardChips(); dealBoard(); };
$("creatorBack").onclick = () => show(landing);
$("logout2").onclick = () => $("logout").onclick();

function renderBoardChips() {
  const box = $("ctopics"); box.innerHTML = "";
  boardTopics.forEach((t, i) => {
    const c = document.createElement("span"); c.className = "chip";
    c.innerHTML = `${t}<span class="x">×</span>`;
    c.querySelector(".x").onclick = () => { boardTopics.splice(i, 1); renderBoardChips(); dealBoard(); };
    box.appendChild(c);
  });
}
/* autocomplete — a round can only be built on a real topic (genre or tag with
   questions behind it), so typing "xwdefef" yields no suggestions and adds nothing */
let suggestItems = [], suggestIdx = -1, suggestTimer = null;
const suggestBox = $("suggest");

function addValidTopic(label) {
  label = (label || "").trim().toLowerCase();
  hideSuggest(); $("topicInput").value = "";
  if (!label || boardTopics.includes(label)) return;
  if (boardTopics.length >= 6) { $("boardHint").textContent = "max 6 rounds — remove one to add another"; return; }
  boardTopics.push(label); renderBoardChips(); dealBoard();
}
function hideSuggest() { suggestBox.hidden = true; suggestItems = []; suggestIdx = -1; }
function hiSuggest() { [...suggestBox.children].forEach((c, i) => c.classList.toggle("on", i === suggestIdx)); }
function renderSuggest(items) {
  suggestItems = items; suggestIdx = -1;
  if (!items.length) { hideSuggest(); return; }
  suggestBox.innerHTML = "";
  items.forEach((s, i) => {
    const el = document.createElement("div"); el.className = "sitem";
    el.innerHTML = `<span class="slabel">${s.label}</span><span class="smeta">${s.kind} · ${s.count}</span>`;
    el.onmousedown = (e) => { e.preventDefault(); addValidTopic(s.label); };
    el.onmouseenter = () => { suggestIdx = i; hiSuggest(); };
    suggestBox.appendChild(el);
  });
  suggestBox.hidden = false;
}
async function fetchSuggest() {
  const q = $("topicInput").value.trim();
  if (q.length < 2) { hideSuggest(); return; }
  try { renderSuggest((await (await fetch(`/api/suggest?q=${encodeURIComponent(q)}`)).json()).suggestions || []); }
  catch (_) { hideSuggest(); }
}
$("topicInput").addEventListener("input", () => { clearTimeout(suggestTimer); suggestTimer = setTimeout(fetchSuggest, 140); });
$("topicInput").addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { e.preventDefault(); suggestIdx = Math.min(suggestIdx + 1, suggestItems.length - 1); hiSuggest(); }
  else if (e.key === "ArrowUp") { e.preventDefault(); suggestIdx = Math.max(suggestIdx - 1, 0); hiSuggest(); }
  else if (e.key === "Enter") { e.preventDefault(); const p = suggestItems[suggestIdx >= 0 ? suggestIdx : 0]; if (p) addValidTopic(p.label); }
  else if (e.key === "Escape") hideSuggest();
});
$("topicInput").addEventListener("blur", () => setTimeout(hideSuggest, 130));
$("addTopic").onclick = () => { const p = suggestItems[suggestIdx >= 0 ? suggestIdx : 0]; if (p) addValidTopic(p.label); else fetchSuggest(); };
document.querySelectorAll("#perRound button").forEach((b) =>
  b.addEventListener("click", () => {
    perRound = +b.dataset.n;
    document.querySelectorAll("#perRound button").forEach((x) => x.classList.toggle("on", x === b));
  })
);

async function dealBoard() {
  if (!boardTopics.length) return;
  const grid = $("bgrid"); grid.innerHTML = "";
  $("boardHint").textContent = "dealing…";
  const url = `/api/board?topics=${encodeURIComponent(boardTopics.join(","))}&n=${perRound}&token=${encodeURIComponent(token)}`;
  let data;
  try { data = await (await fetch(url)).json(); } catch (_) { $("boardHint").textContent = "couldn't reach the server."; return; }
  if (data.error === "auth") return $("logout").onclick();
  const rounds = data.rounds || [];
  const cols = rounds.length;
  grid.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
  // header row
  rounds.forEach((r) => { const h = document.createElement("div"); h.className = "col-h"; h.textContent = r.topic; grid.appendChild(h); });
  // score rows: build row-major so tiles align, filling gaps for thin columns
  for (let row = 0; row < perRound; row++) {
    rounds.forEach((r) => {
      const cell = document.createElement("div"); cell.className = "bcell";
      const c = r.cells[row];
      if (c) {
        cell.innerHTML = `<span class="score">${c.score}</span>`;
        cell.onclick = () => openCell(cell, r.topic, c);
      } else { cell.innerHTML = `<span class="score" style="color:#3a352e">·</span>`; cell.style.cursor = "default"; }
      grid.appendChild(cell);
    });
  }
  grid.querySelectorAll(".bcell").forEach((c, i) => { if ((i + 1) % cols === 0) c.style.borderRight = "0"; });
  grid.querySelectorAll(".col-h").forEach((c, i) => { if ((i + 1) % cols === 0) c.style.borderRight = "0"; });
  $("boardMeta").textContent = `${cols} round${cols > 1 ? "s" : ""} · up to ${perRound} each`;
  updateBoardProgress();
  $("boardHint").textContent = "scores rise with difficulty · cleared cells dim · answers forgive typos & word order";
}
/* how many cells are played, so progress is legible without counting tiles */
function updateBoardProgress() {
  const cells = grid.querySelectorAll(".bcell");
  let total = 0, done = 0;
  cells.forEach((c) => {
    if (c.style.cursor === "default" && !c.classList.contains("done")) return;  // filler
    total++; if (c.classList.contains("done")) done++;
  });
  const el = $("boardProgress");
  if (el) el.textContent = total ? `${done} of ${total} played` : "";
}
$("dealBoard").onclick = dealBoard;

const scrim = $("scrim");
let curCell = null;
function openCell(cell, topic, c) {
  if (cell.classList.contains("done")) return;
  curCell = { cell, ...c };
  $("qmTopic").textContent = topic.toUpperCase();
  $("qmPts").textContent = c.score + " pts";
  $("qmDiff").textContent = DIFF_WORD[c.difficulty] || "";
  $("bq").textContent = c.question;
  const inp = $("bInput"); inp.value = ""; inp.disabled = false;
  $("bSubmit").disabled = false;
  $("bReveal").disabled = false;
  const v = $("bVerdict"); v.className = "bverdict"; v.textContent = "";
  scrim.hidden = false; setTimeout(() => inp.focus(), 40);
}

/* Give up and see the answer. The board never ships answers to the browser, so
   this is a server call. Revealing LOCKS the cell at zero — otherwise you could
   reveal, type it back in and collect full points. */
async function revealBoard() {
  if (!curCell || curCell.cell.classList.contains("done")) return;
  $("bReveal").disabled = true; $("bSubmit").disabled = true; $("bInput").disabled = true;
  let d;
  try {
    d = await (await fetch("/api/reveal", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: curCell.id, token }) })).json();
  } catch (_) { $("bReveal").disabled = false; $("bSubmit").disabled = false; $("bInput").disabled = false; return; }
  const v = $("bVerdict");
  v.className = "bverdict show shown";
  v.innerHTML = `Answer<small><b>${d.answer || "—"}</b></small>`;
  curCell.cell.classList.add("done", "shown");
  curCell.cell.querySelector(".score").textContent = "–";
  updateBoardProgress();
}
async function checkBoard() {
  const g = $("bInput").value.trim(); if (!g) return;
  $("bSubmit").disabled = true; $("bInput").disabled = true;
  let d;
  try {
    d = await (await fetch("/api/check", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: curCell.id, guess: g, token }) })).json();
  } catch (_) { $("bSubmit").disabled = false; $("bInput").disabled = false; return; }
  const v = $("bVerdict");
  if (d.correct) {
    v.className = "bverdict show correct"; v.innerHTML = `Nailed it — +${curCell.score} points.`;
    curCell.cell.classList.add("done", "correct");
  } else {
    v.className = "bverdict show miss"; v.innerHTML = `Not quite.<small>the answer was <b>${d.answer || "—"}</b></small>`;
    curCell.cell.classList.add("done", "wrong");
  }
  // the points value has done its job; a mark reads faster than a dim number
  curCell.cell.querySelector(".score").textContent = d.correct ? "\u2713" : "\u2717";
  updateBoardProgress();
  setTimeout(() => (scrim.hidden = true), 1300);
}
$("bSubmit").onclick = checkBoard;
$("bReveal").onclick = revealBoard;
$("bInput").addEventListener("keydown", (e) => { if (e.key === "Enter") checkBoard(); });
$("qClose").onclick = () => (scrim.hidden = true);
scrim.onclick = (e) => { if (e.target === scrim) scrim.hidden = true; };

/* ── boot: token present → app, else auth screen ───────── */
setAuthMode("login");
if (token) enterApp(localStorage.getItem("fq_user") || "");
else showAuth();
