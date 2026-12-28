const $ = (id) => document.getElementById(id);
const paths = {
  layout: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  history: "M3 11a9 9 0 1 1 2 7 M3 5v6h6 M12 7v5l3 2",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 5 2l-2 2v1 M12 17v.2",
  down: "M6 9l6 6 6-6",
  upload: "M12 16V3m-5 5 5-5 5 5 M3 14v6h18v-6",
  layers: "M2 8l10-5 10 5-10 5z M2 12l10 5 10-5 M2 16l10 5 10-5",
  spark: "M10 4Q11 12 18 13Q11 14 10 22Q9 14 2 13Q9 12 10 4Z M19 2v6m-3-3h6",
  scan: "M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5M2 12h20M8 8h8m-8 8h5",
  settings:
    "M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  play: "M6 4l13 8-13 8z",
  book: "M12 6Q8 3 2 5v15q6-2 10 1 4-3 10-1V5Q16 3 12 6v15",
  minus: "M5 12h14",
  plus: "M5 12h14M12 5v14",
  fit: "M3 4v16M21 4v16M6 12h12m-3-3 3 3-3 3M9 9l-3 3 3 3",
  expand: "M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6",
  left: "M15 6l-6 6 6 6",
  right: "M9 6l6 6-6 6",
  close: "M6 6l12 12M6 18 18 6",
  stop: "M5 5h14v14H5z",
};
function icon(key) {
  return `<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" fill="${["play", "stop"].includes(key) ? "currentColor" : "none"}"><path d="${paths[key]}"/></svg>`;
}
document
  .querySelectorAll("[data-icon]")
  .forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
let books = [],
  book,
  activeModel = { ready: false },
  page = 1,
  zoom = 1,
  running,
  latest,
  pending = false,
  online = false;
const dialog = $("popup");
const mode = () => document.querySelector("[name=mode]:checked").value;
const labels = {
  facsimile: "历史对照基线",
  hierarchy: "多模态重建",
  census: "版式普查",
};
const states = {
  done: "已完成",
  review: "待复核",
  diagnostic: "未通过 · 仅诊断稿",
  running: "运行中",
  failed: "失败",
  cancelled: "已停止",
  interrupted: "服务中断",
};
async function api(path, body) {
  const res = await fetch(
    path,
    body
      ? {
          method: "POST",
          headers: { "X-BookRecon": "1" },
          body: body instanceof File ? body : JSON.stringify(body),
        }
      : {},
  );
  if (!res.headers.get("Content-Type")?.includes("json"))
    throw Error("服务请求失败");
  const value = await res.json();
  if (!res.ok) throw Error(value.error);
  return value;
}
function popup(title, text = "") {
  $("heading").textContent = title;
  $("body").textContent = text;
  if (!dialog.open) dialog.showModal();
}
function error(e) {
  popup("操作未完成", e.message);
}
function add(parent, tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  parent.append(el);
  return el;
}
function select(bookInfo) {
  book = bookInfo;
  $("title").textContent = book?.name || "选择 PDF";
  $("book").title = book?.name || "选择 PDF";
  $("info").textContent = book
    ? `${book.pages} 页 · ${(book.size / 1048576).toFixed(1)} MB`
    : "从本地书库选择";
  $("pager").hidden = !book;
  if (book) {
    $("total").textContent = book.pages;
    $("first").max = $("last").max = book.pages;
    zoom = 1;
    preview(1);
    current();
  }
  render();
}
$("book").onclick = () => {
  popup("本地书库", books.length ? "" : "请先导入 PDF");
  for (const b of books) {
    const btn = add($("body"), "button", b.name);
    add(btn, "small", b.pages + " 页");
    btn.onclick = () => {
      select(b);
      dialog.close();
    };
  }
};
$("upload").onclick = () => $("picker").click();
$("picker").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("upload").disabled = true;
  popup("正在导入", file.name);
  try {
    books = await api("/import?name=" + encodeURIComponent(file.name), file);
    select(books.find((b) => b.name === file.name));
    dialog.close();
  } catch (e) {
    error(e);
  } finally {
    $("upload").disabled = false;
    $("picker").value = "";
  }
};
function preview(n) {
  if (!book) return;
  page = Math.min(book.pages, Math.max(1, Math.trunc(n) || page));
  $("num").value = page;
  $("prev").disabled = page === 1;
  $("next").disabled = page === book.pages;
  $("page").hidden = true;
  $("empty").hidden = false;
  $("empty").textContent = "正在加载…";
  $("page").src =
    "/preview?name=" + encodeURIComponent(book.name) + "&page=" + page;
}
function resize(z = zoom) {
  zoom = Math.max(0.5, Math.min(4, z));
  const el = $("page"),
    box = $("canvas"),
    s = getComputedStyle(box);
  const w =
    box.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
  const h =
    box.clientHeight - parseFloat(s.paddingTop) - parseFloat(s.paddingBottom);
  el.style.width =
    Math.min(w, (h * el.naturalWidth) / el.naturalHeight) * zoom + "px";
  $("zoom").textContent = Math.round(zoom * 100) + "%";
}
$("page").onload = () => {
  $("empty").hidden = true;
  $("page").hidden = false;
  resize();
  $("canvas").scrollTo(0, 0);
};
$("page").onerror = () => {
  $("empty").textContent = "无法预览此页";
};
new ResizeObserver(() => resize()).observe($("canvas"));
$("prev").onclick = () => preview(page - 1);
$("next").onclick = () => preview(page + 1);
$("num").onchange = (e) => preview(Number(e.target.value));
$("num").onkeydown = (e) => {
  if (e.key === "Enter") e.target.blur();
};
$("minus").onclick = () => resize(zoom - 0.25);
$("plus").onclick = () => resize(zoom + 0.25);
$("zoom").onclick = $("fit").onclick = () => resize(1);
$("expand").onclick = () => $("viewer").classList.toggle("full");
document.onkeydown = (e) => {
  if (
    dialog.open ||
    $("models-dialog").open ||
    ["INPUT", "SELECT"].includes(e.target.tagName)
  )
    return;
  if (e.key === "Escape") $("viewer").classList.remove("full");
  if (e.key === "ArrowLeft") preview(page - 1);
  if (e.key === "ArrowRight") preview(page + 1);
};
function current() {
  $("first").value = $("last").value = page;
}
$("current").onclick = current;
$("first").onchange = () => {
  if (+$("last").value < +$("first").value) $("last").value = $("first").value;
};
$("modes").onchange = render;
function render() {
  const ready = activeModel.ready;
  const census = mode() === "census",
    cloud = mode() === "hierarchy";
  $("range").hidden = census;
  $("feedback").hidden = !cloud;
  $("api").hidden = ready;
  $("run").classList.toggle("stop", !!running);
  $("run").disabled =
    pending || !online || (!running && (!book || (cloud && !ready)));
  $("run").innerHTML = running
    ? icon("stop") + "停止任务"
    : icon("play") + (census ? "开始普查" : "开始重建");
  const note = $("note");
  if (running) {
    const seconds = Math.max(0, Math.floor(Date.now() / 1000) - running.start);
    note.textContent =
      (running.mode === "census" ? "全书普查" : running.stage) +
      " · " +
      seconds +
      " 秒 ";
    add(note, "button", "查看任务").onclick = historyView;
  } else if (latest && latest.mode === mode() && latest.name === book?.name) {
    const message = labels[latest.mode] + states[latest.state] + " ";
    if (note.firstChild?.textContent !== message) {
      note.textContent = message;
      add(note, "button", "查看记录").onclick = historyView;
    }
  } else if (cloud) {
    note.textContent = ready
      ? activeModel.model + " · "
      : "填写 API Key 后可运行。";
    add(note, "button", "模型设置").onclick = openModelSettings;
  } else note.textContent = "";
}
async function historyView() {
  try {
    const jobs = await api("/jobs");
    popup("运行记录", jobs.length ? "" : "暂无任务。运行后可在这里查看结果。");
    for (const j of jobs) {
      const row = add($("body"), "div", "");
      row.className = "record";
      add(row, "b", j.name);
      const [start, end] = j.pages.split("-");
      const range = start === end ? start : j.pages;
      add(
        row,
        "span",
        [
          labels[j.mode],
          j.pages === "全书" ? j.pages : "第 " + range + " 页",
          states[j.state],
        ].join(" · "),
      );
      add(
        row,
        "small",
        new Date(j.start * 1000).toLocaleString() + " · " + j.id,
      );
      for (const kind of ["diagnostic", "review"]) {
        for (const [n, reasons] of Object.entries(j.quality?.[kind] || {})) {
          add(row, "small", (Number(n) ? "第 " + n + " 页" : n) + " · " + reasons.join("、"));
        }
      }
      if (j.state === "failed")
        add(row, "small", j.error + "，请运行 bookrecon doctor 检查环境");
      for (const [file, label] of Object.entries(j.files)) {
        const link = add(row, "a", label);
        link.href = "/files/" + j.id + "/" + file;
        link.target = "_blank";
        link.rel = "noopener";
      }
    }
  } catch (e) {
    error(e);
  }
}
$("history").onclick = historyView;
$("work").onclick = () => dialog.close();
$("help").onclick = () =>
  popup(
    "使用说明",
    "从本地书库选择 PDF，或导入文件到 data/books。页码按 PDF 顺序计算，可用方向键翻页。重建需要多模态模型，可在「模型设置」中查看地址和填写 API Key。版式普查会抽样分析整本书。结果保存在 results/runs/studio 对应任务目录中。关闭网页后任务继续运行，请保持本地服务开启。",
  );
async function poll() {
  try {
    const jobs = await api("/jobs");
    const previous = running;
    running = jobs.find((j) => j.state === "running");
    if (previous && !running) {
      latest = jobs.find((j) => j.id === previous.id);
      if (dialog.open && $("heading").textContent === "运行记录") historyView();
    }
    online = true;
  } catch {
    online = false;
  }
  $("health").textContent = online ? "本地服务在线" : "服务已断开";
  $("health").classList.toggle("off", !online);
  render();
}
$("run").onclick = async () => {
  pending = true;
  render();
  try {
    if (running) {
      if (confirm("停止当前任务？")) await api("/stop", { id: running.id });
    } else {
      const data = {
        name: book.name,
        mode: mode(),
        first: $("first").value,
        last: $("last").value,
        dpi: $("dpi").value,
        rounds: $("rounds").value,
      };
      if (
        mode() !== "census" &&
        (!$("first").checkValidity() ||
          !$("last").checkValidity() ||
          !+data.first ||
          +data.first > +data.last ||
          +data.last > book.pages)
      )
        throw Error("请输入有效的起止页码");
      if (
        mode() === "hierarchy" &&
        !confirm(
          "将书页图像和文字发送到 " +
            activeModel.base_url +
            "，可能产生费用。继续运行？",
        )
      )
        return;
      if (data.mode === "hierarchy") data.base_url = activeModel.base_url;
      const id = await api("/run", data);
      running = { ...data, id, start: Date.now() / 1000, stage: "正在启动" };
    }
    await poll();
  } catch (e) {
    error(e);
  } finally {
    pending = false;
    render();
  }
};
async function init() {
  render();
  try {
    const data = await api("/library");
    books = data.books;
    activeModel = data.model;
    select(books[0]);
  } catch (e) {
    error(e);
  }
  await poll();
  setInterval(poll, 2000);
}
const modelDialog = $("models-dialog");
let originalModel;
function fillModelInputs(settings) {
  $("model-url").value = settings.base_url;
  $("model-name").value = settings.model;
  $("model-key").value = "";
  updateKeyHelp();
}
function updateKeyHelp() {
  let reusesKey = false;
  try {
    reusesKey =
      activeModel.ready &&
      new URL($("model-url").value).origin ===
        new URL(activeModel.base_url).origin;
  } catch {
    // The address may be incomplete while the user is editing.
  }
  $("model-key").placeholder = reusesKey
    ? "留空沿用当前密钥"
    : "输入该服务的 API Key";
  const sourceMap = {
    environment: "已读取启动环境中的密钥。",
    file: "已从本地 .env 加载长期保存的密钥。",
    session: "当前会话已配置密钥。",
  };
  const source = sourceMap[activeModel.key_source] || "";
  const persistNote = $("model-persist").checked
    ? "保存后将写入本地 .env（仅当前用户可读），CLI 与工作台均可长期复用。"
    : "仅保存在本次工作台会话中，关闭服务后失效。";
  $("model-key-note").textContent = (reusesKey ? source : "") + persistNote;
}
async function openModelSettings() {
  try {
    const info = await api("/model-settings");
    activeModel = info.active;
    originalModel = info.original;
    fillModelInputs(activeModel);
    $("model-message").textContent = "";
    $("local-model-list").replaceChildren();
    for (const [label, available] of Object.entries(info.local_models)) {
      const row = add($("local-model-list"), "li", "");
      add(row, "span", label);
      const status = add(row, "small", available ? "已找到" : "未找到或已禁用");
      status.classList.toggle("available", available);
    }
    if (!modelDialog.open) modelDialog.showModal();
    render();
  } catch (e) {
    error(e);
  }
}
$("models").onclick = openModelSettings;
$("models-close").onclick = () => modelDialog.close();
modelDialog.onclose = () => {
  $("model-key").value = "";
};
$("models-preset").onclick = () => {
  fillModelInputs(originalModel);
  $("model-message").textContent = "已填入原来的 DeepSeek 地址和模型。";
};
$("model-url").oninput = updateKeyHelp;
$("model-persist").onchange = updateKeyHelp;
async function submitSettings(test) {
  if (!$("models-form").reportValidity()) return;
  const persist = $("model-persist").checked;
  const fields = {
    base_url: $("model-url").value,
    model: $("model-name").value,
    api_key: $("model-key").value,
    persist,
  };
  const message = $("model-message");
  $("models-test").disabled = $("models-save").disabled = true;
  message.textContent = test ? "正在请求模型列表…" : "";
  try {
    const result = await api("/model-settings" + (test ? "/test" : ""), fields);
    if (test) {
      message.textContent = result.message;
    } else {
      activeModel = result;
      fillModelInputs(activeModel);
      render();
      if (activeModel.ready) {
        message.textContent = persist
          ? "已长期保存到本地 .env，下次启动自动生效。"
          : "配置已应用（仅本次会话有效）。";
      } else {
        message.textContent = "地址和模型已应用，填写密钥后可运行。";
      }
    }
  } catch (e) {
    message.textContent = e.message;
  } finally {
    $("models-test").disabled = $("models-save").disabled = false;
  }
}
$("models-test").onclick = () => submitSettings(true);
$("models-form").onsubmit = (event) => {
  event.preventDefault();
  submitSettings(false);
};
init();
