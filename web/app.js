"use strict";

const $ = (id) => document.getElementById(id);
const CATEGORIES = {
  scratch: { ru: "Царапина", color: "#f87171" },
  chip: { ru: "Скол", color: "#fb923c" },
  dent: { ru: "Вмятина", color: "#facc15" },
  missing_part: { ru: "Отсутствует деталь", color: "#e879f9" },
  contamination: { ru: "Загрязнение", color: "#22d3ee" },
  other: { ru: "Прочее", color: "#cbd5e1" },
};
const ANGLES = ["front", "back", "top", "bottom", "left", "right", "lid", "deck", "folded", "screen", "port", "detail"];

const state = {
  key: localStorage.getItem("multiseek.key") || "dev-key-pilot",
  demoActs: [],
  result: null,
  activePair: 0,
  hover: -1,
  busy: false,
};

const setKey = (value) => {
  state.key = value.trim();
  localStorage.setItem("multiseek.key", state.key);
};

/* ---------- form ---------- */

function angleList() {
  const dl = document.createElement("datalist");
  dl.id = "angleOptions";
  dl.innerHTML = ANGLES.map((a) => `<option value="${a}"></option>`).join("");
  document.body.appendChild(dl);
}

function addRow(which, angle = "", url = "") {
  const host = which === "handover" ? $("rowsHandover") : $("rowsReturn");
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = `
    <input class="angle" list="angleOptions" placeholder="ракурс" value="${escapeAttr(angle)}">
    <input class="url" placeholder="url снимка" value="${escapeAttr(url)}">
    <button class="rm" title="Удалить">×</button>`;
  row.querySelector(".rm").addEventListener("click", () => {
    row.remove();
    if (!host.children.length) addRow(which);
  });
  host.appendChild(row);
  return row;
}

function collect(which) {
  const host = which === "handover" ? $("rowsHandover") : $("rowsReturn");
  const rows = [...host.querySelectorAll(".row")];
  const photos = [];
  for (const row of rows) {
    const angle = row.querySelector(".angle").value.trim();
    const url = row.querySelector(".url").value.trim();
    if (!url) continue;
    if (!angle) throw new Error("Укажите ракурс для каждого снимка");
    photos.push({ angle, url });
  }
  return photos;
}

function angleFromName(name) {
  const base = (name || "").replace(/\.[^.]+$/, "").toLowerCase();
  const clean = base.replace(/[^a-zа-я0-9]+/gi, "_").replace(/^_+|_+$/g, "");
  return clean || "angle";
}

async function uploadFiles(which, files) {
  if (!files || !files.length) return;
  note(`Загрузка ${files.length} фото…`);
  try {
    for (const file of files) {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/v1/uploads", {
        method: "POST",
        headers: { Authorization: `Bearer ${state.key}` },
        body: fd,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data?.error?.message || `Ошибка загрузки (${res.status})`);
      addRow(which, data.angle_hint || angleFromName(file.name), data.url);
    }
    note("Фото загружены. Проверьте ракурсы и запустите проверку.");
  } catch (err) {
    note(err.message, "error");
  }
}

function note(text, kind = "") {
  const node = $("submitNote");
  node.textContent = text;
  node.className = `submit-note ${kind}`;
}

/* ---------- API ---------- */

async function api(path, options = {}) {
  const headers = Object.assign(
    { Authorization: `Bearer ${state.key}` },
    options.headers || {}
  );
  const res = await fetch(path, { ...options, headers });
  const type = res.headers.get("content-type") || "";
  const data = type.includes("json") ? await res.json().catch(() => null) : null;
  if (!res.ok) {
    const message = data?.error?.message || `Ошибка ${res.status}`;
    const details = data?.error?.details;
    const err = new Error(message);
    err.details = details;
    err.status = res.status;
    throw err;
  }
  return data;
}

function showError(err) {
  const box = $("errorBox");
  box.classList.remove("hidden");
  box.innerHTML = `<b>${escapeHtml(err.message || "Ошибка")}</b>
    <div>${escapeHtml(
      err.details ? JSON.stringify(err.details) : "Проверьте ключ доступа, формат данных и ссылки на снимки."
    )}</div>`;
  box.scrollIntoView({ behavior: "smooth", block: "center" });
}

/* ---------- run ---------- */

async function runCheck() {
  if (state.busy) return;
  $("errorBox").classList.add("hidden");
  let payload;
  try {
    payload = {
      act_id: $("actId").value.trim(),
      unit_id: $("unitId").value.trim(),
      equipment_type: $("equipmentType").value,
      handover_photos: collect("handover"),
      return_photos: collect("return"),
    };
    if (!payload.act_id || !payload.unit_id) throw new Error("Укажите ID акта и ID единицы");
    if (!payload.handover_photos.length) throw new Error("Добавьте хотя бы одно фото выдачи");
    if (!payload.return_photos.length) throw new Error("Добавьте хотя бы одно фото возврата");
  } catch (err) {
    showError(err);
    return;
  }

  state.busy = true;
  const btn = $("runBtn");
  btn.classList.add("loading");
  btn.disabled = true;
  note("Сопоставление ракурсов и поиск различий…");
  try {
    const data = await api("/v1/acts/check?explain=true", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.result = data;
    note("Готово. Решение принимает сотрудник.");
    render(data);
  } catch (err) {
    showError(err);
    note("Проверка не выполнена.", "error");
  } finally {
    state.busy = false;
    btn.classList.remove("loading");
    btn.disabled = false;
  }
}

/* ---------- render ---------- */

const verdictMeta = {
  review_needed: {
    title: "Нужна проверка человеком",
    sub: "Найдены области, похожие на повреждения. Решение и ответственность — за сотрудником.",
    icon: "!",
    cls: "",
  },
  no_differences: {
    title: "Различий не найдено",
    sub: "Выше порога уверенности отличий не обнаружено. Итоговое решение принимает сотрудник.",
    icon: "✓",
    cls: "clean",
  },
};

function render(data) {
  const card = $("verdictCard");
  const meta = verdictMeta[data.verdict] || verdictMeta.review_needed;
  card.className = `verdict-card ${meta.cls}`;
  $("verdictIcon").textContent = meta.icon;
  $("verdictTitle").textContent = meta.title;
  $("verdictSub").textContent = meta.sub;
  $("timeValue").textContent = `${(data.processing_ms / 1000).toFixed(1)} с`;
  $("diffCount").textContent = String(data.differences.length);
  $("profileValue").textContent = data.profile;
  $("reasons").innerHTML = (data.reasons || [])
    .slice(0, 6)
    .map((r) => `<span>${escapeHtml(r)}</span>`)
    .join("");

  const tabs = $("tabs");
  tabs.innerHTML = "";
  data.pairs.forEach((pair, index) => {
    const count = pair.differences.length;
    const tab = document.createElement("button");
    tab.className = `tab${index === 0 ? " active" : ""}`;
    let dot = count ? "warn" : "";
    if (pair.status !== "ok") dot = "bad";
    tab.innerHTML = `<i class="${dot}"></i> ${escapeHtml(pair.angle)} <span class="conf">${
      pair.status === "ok" ? count : "!"
    }</span>`;
    tab.addEventListener("click", () => {
      state.activePair = index;
      [...tabs.children].forEach((n) => n.classList.remove("active"));
      tab.classList.add("active");
      selectPair(index);
    });
    tabs.appendChild(tab);
  });

  $("results").classList.remove("hidden");
  state.activePair = Math.min(state.activePair, data.pairs.length - 1);
  selectPair(Math.max(0, state.activePair));
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

function selectPair(index) {
  const data = state.result;
  if (!data || !data.pairs[index]) return;
  state.activePair = index;
  state.hover = -1;
  const pair = data.pairs[index];
  $("pairTitle").textContent = `Ракурс «${pair.angle}» · ${pair.status === "ok" ? "совмещён" : "не совмещён"}`;

  const artifacts = pair.artifacts || {};
  viewer.setImages({
    handover: artifacts.handover || "",
    return: artifacts.return || "",
    heatmap: artifacts.heatmap || "",
  });
  viewer.reset();

  const foot = $("viewerFoot");
  const align = pair.alignment;
  const items = [
    `inliers ${align.inliers}`,
    `overlap ${(align.overlap * 100).toFixed(0)}%`,
    `align ${align.quality.toFixed(2)}`,
    `quality ${pair.return_photo.quality.toFixed(2)}`,
    `${(pair.timings_ms.total || 0).toFixed(0)} ms`,
  ];
  foot.innerHTML =
    items.map((t) => `<span>${escapeHtml(t)}</span>`).join("") +
    (pair.warnings || []).map((w) => `<span class="warn">${escapeHtml(w)}</span>`).join("");

  const list = $("diffList");
  list.innerHTML = "";
  if (!pair.differences.length) {
    list.innerHTML = `<div class="empty-note">${
      pair.status === "ok"
        ? "Различий выше порога нет."
        : "Ракурсы не удалось совместить. Нужна ручная проверка."
    }</div>`;
  }
  pair.differences.forEach((diff, i) => {
    const cat = CATEGORIES[diff.category] || CATEGORIES.other;
    const node = document.createElement("div");
    node.className = "diff";
    node.style.setProperty("--c", cat.color);
    node.innerHTML = `
      <div class="diff-top">
        <span class="cat" style="--c:${cat.color}">${cat.ru}</span>
        <span class="conf">${diff.confidence.toFixed(2)}</span>
      </div>
      <div class="confbar"><i style="width:${Math.round(diff.confidence * 100)}%"></i></div>
      <div class="diff-meta">bbox [${diff.bbox.join(", ")}] · ${escapeHtml(diff.reason || "")}</div>`;
    node.addEventListener("mouseenter", () => {
      state.hover = i;
      viewer.draw();
    });
    node.addEventListener("mouseleave", () => {
      state.hover = -1;
      viewer.draw();
    });
    node.addEventListener("click", () => {
      state.hover = i;
      viewer.focus(diff.bbox);
      [...list.children].forEach((n) => n.classList.remove("active"));
      node.classList.add("active");
    });
    list.appendChild(node);
  });

  const standard = {
    act_id: data.act_id,
    verdict: data.verdict,
    differences: data.differences,
  };
  $("jsonView").textContent = JSON.stringify(standard, null, 2);
  viewer.draw();
}

/* ---------- canvas viewer ---------- */

const viewer = (() => {
  const host = $("canvasHost");
  const canvas = $("canvas");
  const ctx = canvas.getContext("2d");
  const images = { handover: null, return: null, heatmap: null };
  const view = { zoom: 1, x: 0, y: 0 };
  let drag = null;
  let dirty = false;

  function setImages(urls) {
    const load = (url) =>
      new Promise((resolve) => {
        if (!url) return resolve(null);
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => resolve(null);
        img.src = url;
      });
    images.handover = null;
    images.return = null;
    images.heatmap = null;
    Promise.all([load(urls.handover), load(urls.return), load(urls.heatmap)]).then(
      ([h, r, m]) => {
        images.handover = h;
        images.return = r;
        images.heatmap = m;
        draw();
      }
    );
  }

  function size() {
    const dpr = window.devicePixelRatio || 1;
    const rect = host.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    return { w: canvas.width, h: canvas.height, dpr };
  }

  function draw() {
    const { w, h, dpr } = size();
    ctx.clearRect(0, 0, w, h);
    const img = images.handover;
    $("canvasEmpty").classList.toggle("show", !img);
    if (!img) return;

    const iw = img.naturalWidth;
    const ih = img.naturalHeight;
    const fit = Math.min(w / iw, h / ih) * 0.94;
    const scale = fit * view.zoom;
    const cx = w / 2 + view.x * dpr;
    const cy = h / 2 + view.y * dpr;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(scale, scale);
    ctx.translate(-iw / 2, -ih / 2);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0);

    const blend = Number($("blend").value) / 100;
    if (images.return && blend > 0.01) {
      ctx.globalAlpha = blend;
      ctx.drawImage(images.return, 0, 0);
      ctx.globalAlpha = 1;
    }
    if (images.heatmap && $("toggleHeat").checked) {
      ctx.globalAlpha = 0.58;
      ctx.drawImage(images.heatmap, 0, 0);
      ctx.globalAlpha = 1;
    }

    const data = state.result;
    if (data && $("toggleBoxes").checked) {
      const pair = data.pairs[state.activePair];
      if (pair) {
        pair.differences.forEach((diff, index) => {
          const cat = CATEGORIES[diff.category] || CATEGORIES.other;
          const [x1, y1, x2, y2] = diff.bbox;
          const active = index === state.hover;
          ctx.lineWidth = (active ? 2.6 : 1.6) / view.zoom;
          ctx.strokeStyle = cat.color;
          ctx.shadowColor = cat.color;
          ctx.shadowBlur = active ? 10 : 0;
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
          ctx.shadowBlur = 0;
          const label = `${cat.ru} ${diff.confidence.toFixed(2)}`;
          const font = Math.max(10, 13 / view.zoom);
          ctx.font = `600 ${font}px Inter, system-ui, sans-serif`;
          const tw = ctx.measureText(label).width;
          const pad = 3 / view.zoom;
          const ly = Math.max(y1 - 4 / view.zoom, font + pad);
          ctx.fillStyle = cat.color;
          ctx.fillRect(x1, ly - font - pad, tw + pad * 2, font + pad * 2);
          ctx.fillStyle = "#0a0c0f";
          ctx.fillText(label, x1 + pad, ly - pad);
        });
      }
    }
    ctx.restore();
    $("toggleHeat").disabled = !images.heatmap;
    dirty = false;
  }

  function schedule() {
    if (dirty) return;
    dirty = true;
    requestAnimationFrame(draw);
  }

  function reset() {
    view.zoom = 1;
    view.x = 0;
    view.y = 0;
    $("blend").value = 100;
    $("toggleHeat").checked = false;
    $("toggleBoxes").checked = true;
    schedule();
  }

  function focus(bbox) {
    const img = images.handover;
    if (!img) return;
    const iw = img.naturalWidth;
    const ih = img.naturalHeight;
    const [x1, y1, x2, y2] = bbox;
    const bw = Math.max(x2 - x1, 20);
    const bh = Math.max(y2 - y1, 20);
    const rect = host.getBoundingClientRect();
    const zoom = Math.min(8, Math.max(2, Math.min(rect.width * 0.6 / bw, rect.height * 0.6 / bh)));
    view.zoom = zoom;
    const fit = Math.min(
      (canvas.width) / iw,
      (canvas.height) / ih
    ) * 0.94;
    const dpr = window.devicePixelRatio || 1;
    const bx = (x1 + x2) / 2 - iw / 2;
    const by = (y1 + y2) / 2 - ih / 2;
    view.x = (-bx * fit * zoom) / dpr;
    view.y = (-by * fit * zoom) / dpr;
    $("blend").value = 100;
    schedule();
  }

  host.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const rect = host.getBoundingClientRect();
      const mx = e.clientX - rect.left - rect.width / 2;
      const my = e.clientY - rect.top - rect.height / 2;
      const old = view.zoom;
      const next = Math.min(8, Math.max(1, old * Math.exp(-e.deltaY * 0.0015)));
      if (next === old) return;
      const k = next / old;
      view.x = mx - (mx - view.x) * k;
      view.y = my - (my - view.y) * k;
      view.zoom = next;
      schedule();
    },
    { passive: false }
  );

  host.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y };
    host.classList.add("dragging");
    host.setPointerCapture(e.pointerId);
  });
  host.addEventListener("pointermove", (e) => {
    if (!drag) return;
    view.x = drag.vx + (e.clientX - drag.x);
    view.y = drag.vy + (e.clientY - drag.y);
    schedule();
  });
  host.addEventListener("pointerup", () => {
    drag = null;
    host.classList.remove("dragging");
  });
  host.addEventListener("pointercancel", () => {
    drag = null;
    host.classList.remove("dragging");
  });

  new ResizeObserver(() => schedule()).observe(host);
  ["blend", "toggleHeat", "toggleBoxes"].forEach((id) =>
    $(id).addEventListener("input", schedule)
  );

  return { setImages, draw: schedule, reset, focus };
})();

/* ---------- demo ---------- */

async function loadDemoList() {
  try {
    const data = await api("/demo/acts");
    state.demoActs = data.acts || [];
    const select = $("demoSelect");
    state.demoActs.forEach((item) => {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.label;
      select.appendChild(opt);
    });
  } catch {
    /* demo is optional */
  }
}

function fillAct(act) {
  $("actId").value = act.act_id;
  $("unitId").value = act.unit_id;
  $("equipmentType").value = act.equipment_type;
  $("rowsHandover").innerHTML = "";
  $("rowsReturn").innerHTML = "";
  act.handover_photos.forEach((p) => addRow("handover", p.angle, p.url));
  act.return_photos.forEach((p) => addRow("return", p.angle, p.url));
}

async function runDemo() {
  const select = $("demoSelect");
  const id = select.value || state.demoActs[0]?.id;
  let item = state.demoActs.find((a) => a.id === id);
  if (!item) {
    await loadDemoList();
    item = state.demoActs[0];
  }
  if (!item) {
    showError(new Error("Демо-набор не найден. Сгенерируйте его скриптом make_dataset.py."));
    return;
  }
  fillAct(item.act);
  select.value = item.id;
  await runCheck();
}

/* ---------- misc ---------- */

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}
function escapeAttr(value) {
  return escapeHtml(value).replace(/`/g, "&#96;");
}

$("runBtn").addEventListener("click", runCheck);
$("loadDemo").addEventListener("click", runDemo);
$("resetView").addEventListener("click", () => viewer.reset());

$("apiKey").value = state.key;
$("apiKey").addEventListener("change", (e) => setKey(e.target.value));

document.querySelectorAll("[data-add]").forEach((btn) =>
  btn.addEventListener("click", () => addRow(btn.dataset.add))
);
document.querySelectorAll("[data-file]").forEach((input) =>
  input.addEventListener("change", async (e) => {
    await uploadFiles(input.dataset.file, e.target.files);
    input.value = "";
  })
);
document.querySelectorAll("[data-drop]").forEach((zone) => {
  const which = zone.dataset.drop;
  ["dragenter", "dragover"].forEach((evt) =>
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.add("over");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.remove("over");
    })
  );
  zone.addEventListener("drop", (e) => uploadFiles(which, e.dataTransfer.files));
});

$("reportBtn").addEventListener("click", async () => {
  const actId = $("actId").value.trim();
  if (!actId) return;
  try {
    const res = await fetch(`/v1/acts/${encodeURIComponent(actId)}/report`, {
      headers: { Authorization: `Bearer ${state.key}` },
    });
    if (!res.ok) throw new Error("Отчёт не найден");
    const blob = await res.blob();
    window.open(URL.createObjectURL(blob), "_blank");
  } catch (err) {
    showError(err);
  }
});

$("deleteBtn").addEventListener("click", async () => {
  const actId = $("actId").value.trim();
  if (!actId || !confirm(`Удалить сохранённые данные акта ${actId}?`)) return;
  try {
    const data = await api(`/v1/acts/${encodeURIComponent(actId)}`, { method: "DELETE" });
    $("results").classList.add("hidden");
    note(`Удалено наборов: ${data.deleted_runs}.`, "warn");
  } catch (err) {
    showError(err);
  }
});

(async function init() {
  angleList();
  addRow("handover", "front");
  addRow("return", "front");
  try {
    const res = await fetch("/healthz");
    $("health").classList.add(res.ok ? "ok" : "bad");
    $("health").innerHTML = `<i></i> ${res.ok ? "сервис доступен" : "нет связи"}`;
  } catch {
    $("health").classList.add("bad");
  }
  await loadDemoList();
  if (state.demoActs.length) {
    const opt = $("demoSelect");
    opt.value = state.demoActs[0].id;
  }
})();
