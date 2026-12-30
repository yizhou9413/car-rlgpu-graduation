import { labelOf, shortGroups, rewardGroups, quick, parseReward, signalMetrics } from "./signals.js";
import { demonstration } from "./demo.js";
import { icon } from "./icons.js";
import { chart, spark, formatMetric } from "./charts.js";
import { drawScene, PlaybackClock } from "./scenes.js";

const $ = id => document.getElementById(id);
const demo = demonstration();
const recordLimit = 6000;
const knownAlgorithms = ["ppo", "sac", "td3", "rarl"];
const int = new Intl.NumberFormat("zh-CN");
const narrow = matchMedia("(max-width: 530px)");
const filterLabel = () => (narrow.matches ? "全部" : "全部算法");
narrow.addEventListener("change", () => {
  $("algorithm").options[0].text = filterLabel();
});
const outcome = {
  0: ["采样中", ""],
  1: ["任务失败", "failed"],
  2: ["达到时限", "timeout"],
  3: ["任务成功", "success"],
};
const featureLabels = { small: "小幅随机化", big: "大幅随机化" };
let runs = [];
let run = demo.run;
let frame = null;
let page = 0;
let pageSize = 1;
let selected = null;
let tab = "quick";
let metric = "mean_reward";
let records = [];
let snapshots = [];
let recordPage = 0;
const rowsPerPage = 24;
let pendingResample = null;
let reviewing = false;
let replaying = false;
const playback = new PlaybackClock();
let lastPaint = 0;
let lastSample = 0;
let visibleCards = [];
let manualSource = false;
let reachable = true;
let generation = 0;
let etag = null;
let toastTimer;

function node(tag, className, value) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (value !== undefined) item.textContent = value;
  return item;
}

function changeText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function button(label, callback, className) {
  const item = node("button", className, label);
  item.type = "button";
  item.addEventListener("click", callback);
  return item;
}

const fmt = (value, decimals = 2) => (Number.isFinite(value) ? value.toFixed(decimals) : "—");
const count = value => (Number.isFinite(value) ? int.format(value) : "—");
const signed = value => (Number.isFinite(value) ? (value >= 0 ? "+" : "") + fmt(value) : "—");
const envName = id => `ENV ${String(id).padStart(3, "0")}`;
const signal = (row, group, name) => row[group]?.[run.groups[group]?.columns.indexOf(name)];
const poseOf = row => ["x_m", "y_m", "yaw_rad"].map(name => signal(row, "state", name));
const featureName = value => featureLabels[value] || value || "关闭";
const clock = date => new Date(date * 1000).toLocaleTimeString("zh-CN", { hour12: false });

function message(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    $("toast").hidden = true;
  }, 2800);
}

function phase() {
  if (replaying) return ["快照回放", ""];
  if (reviewing) return [run.id === "demo" ? "演示已暂停" : "画面已暂停", "done"];
  if (run.id === "demo") return ["演示模式", ""];
  if (!reachable) return ["连接中断", "stale"];
  if (!frame) return ["等待采样", "stale"];
  const terminal = {
    finished: ["训练已完成", "done"],
    interrupted: ["训练已中断", "stale"],
    failed: ["训练失败", "stale"],
  };
  if (terminal[frame.status]) return terminal[frame.status];
  if (Date.now() / 1000 - frame.captured_at > Math.max(run.period * 4, 6)) return ["遥测暂未更新", "stale"];
  return ["实时连接", "live"];
}

const plot = chart($("return-plot"), $("tooltip"));
const selectedRow = () => frame?.envs.find(row => row.id === selected);
const options = { reference: true, trail: true };

function renderStatus() {
  const [text, style] = phase();
  changeText($("source-status").lastElementChild, text);
  $("source-status").className = `status-chip ${style}`;
  changeText($("last-update"), frame?.captured_at ? `更新于 ${clock(frame.captured_at)}` : "");
  $("resample").disabled = reviewing || !!pendingResample || (run.id !== "demo" && style !== "live");
  $("scene-pause").disabled = $("pause").disabled = !snapshots.length;
  const demoMode = run.id === "demo";
  const rate = $("playback-rate");
  rate.options[0].hidden = demoMode;
  changeText(rate.options[0], frame && frame.status !== "running" ? "最新" : "实时");
  const value = demoMode || reviewing ? String(playback.rate) : "live";
  if (rate.value !== value) rate.value = value;
  rate.disabled = !demoMode && snapshots.length < 2;
  rate.title = demoMode
    ? "演示播放倍率 · 1× 对应实际仿真时间"
    : rate.disabled
      ? "至少需要两帧快照才能回放"
      : "选择倍率回放已接收的快照，选择实时返回最新画面";
}

function renderSummary() {
  const history = frame?.history || [];
  const metrics = frame?.metrics || {};
  const step = frame?.final_global_step ?? frame?.global_step;
  const planned = run.planned_global_steps ?? run.num_envs * run.horizon * run.epochs;
  const ratio = planned && step != null ? Math.min(100, (step / planned) * 100) : 0;
  changeText($("steps"), count(step));
  changeText($("percent"), planned && frame ? fmt(ratio, 1) + "%" : "");
  $("steps").closest(".stat").title = "计划采样 " + count(planned) + " 步";
  $("steps").classList.toggle("long", step >= 10000000);
  $("progress-bar").style.width = ratio + "%";
  for (const [id, key, color] of [
    ["mean", "mean_reward", "brand"],
    ["episode", "episode_return", "blue"],
  ]) {
    const values = history
      .map(p => p[key])
      .filter(Number.isFinite)
      .slice(-60);
    const value = values.at(-1);
    changeText($(id), signed(value));
    const delta = $(id + "-delta");
    if (values.length > 1) {
      const d = value - values.at(-2);
      const diff = node("b", d >= 0 ? "positive" : "negative", (d >= 0 ? "↑ " : "↓ ") + fmt(Math.abs(d), 3));
      delta.replaceChildren(diff, node("small", "", "较上次"));
      delta.title = "与上一个有数据的窗口对比";
    } else changeText(delta, values.length ? "首个有效窗口" : id === "mean" ? "等待采样" : "等待回合结束");
    spark($(id + "-spark"), values, color);
  }
  changeText($("completed"), count(metrics.completed));
  const rateKey = run.metrics.success_rate ? "success_rate" : "timeout_rate";
  const rate = metrics[rateKey];
  changeText($("outcomes"), (rateKey === "timeout_rate" ? "超时率 " : "成功率 ") + formatMetric(rateKey, rate));
  const donut = $("donut");
  const success = (metrics.success_rate || 0) * 100,
    timeout = (metrics.timeout_rate || 0) * 100;
  donut.style.background =
    metrics.completed && Number.isFinite(rate)
      ? `conic-gradient(var(--brand) 0 ${success}%,var(--orange) ${success}% ${success + timeout}%,var(--negative) 0)`
      : "var(--faint)";
  donut.title = metrics.completed
    ? `${run.metrics.success_rate ? "成功 " + fmt(success, 1) + "% · " : ""}超时 ${fmt(timeout, 1)}% · 失败 ${fmt(Math.max(0, 100 - success - timeout), 1)}%`
    : "等待回合结束";
  donut.setAttribute("aria-label", donut.title);
}

function makeCard() {
  const card = button("", () => selectEnv(Number(card.dataset.id)), "env-card");
  const title = node("span", "env-title");
  title.append(node("i"), node("strong"), node("span", "env-reward"));
  const canvas = node("canvas", "env-canvas");
  canvas.setAttribute("aria-hidden", "true");
  const foot = node("span", "env-footer");
  foot.append(node("b"), node("span", "", "m/s"));
  card.append(title, canvas, node("span", "env-ep"), foot);
  card.addEventListener("dblclick", () => setView(1));
  return card;
}

function drawRow(card, row) {
  const [title, canvas, episode, foot] = card.children;
  title.firstChild.className = outcome[row.outcome]?.[1] || "";
  changeText(title.lastChild, signed(row.reward));
  title.lastChild.classList.toggle("negative", row.reward < 0);
  changeText(episode, `回合 ${row.episode}  ·  ${fmt(row.episode_step * run.dt)} s  ·  第 ${row.episode_step} 步`);
  changeText(foot.firstChild, fmt(signal(row, "diagnostics", "speed_m_s")));
  drawScene(canvas, run, poseOf(row), row.trail || [], {
    ...options, route: row.route, preview: row.preview, focus: pageSize === 1,
  });
}

function renderScenes() {
  visibleCards = [];
  const all = frame?.envs || [];
  const pages = Math.max(1, Math.ceil(all.length / pageSize));
  page = Math.max(0, Math.min(page, pages - 1));
  const rows = all.slice(page * pageSize, (page + 1) * pageSize);
  const grid = $("scene-grid");
  grid.dataset.size = pageSize;
  const selector = $("env-select");
  const key = all.map(row => row.id).join(",");
  if (selector.dataset.ids !== key) {
    selector.replaceChildren(...all.map(row => new Option(envName(row.id), row.id)));
    selector.dataset.ids = key;
  }
  selector.disabled = !rows.length;
  selector.value = selected;
  changeText($("scene-caption"), `${all.length} / ${count(run.num_envs)} 个环境`);
  changeText($("page-position"), rows.length ? `${page + 1} / ${pages}` : "");
  $("prev").disabled = !page;
  $("next").disabled = page + 1 >= pages;
  if (!rows.length) {
    grid.replaceChildren(node("p", "empty", frame ? "本次运行没有采样帧" : "等待环境快照…"));
    return;
  }
  if (grid.children.length !== rows.length || !grid.firstChild.classList.contains("env-card")) {
    grid.replaceChildren(...rows.map(makeCard));
  }
  // In the all-samples view, draw only visible canvases and one row of overscan.
  const viewport = pageSize === 100 ? grid.getBoundingClientRect() : null;
  const visible =
    viewport &&
    Array.from(grid.children, card => {
      const box = card.getBoundingClientRect();
      return box.bottom >= viewport.top - box.height && box.top <= viewport.bottom + box.height;
    });
  rows.forEach((row, i) => {
    const card = grid.children[i];
    const active = row.id === selected;
    card.dataset.id = row.id;
    card.classList.toggle("selected", active);
    card.setAttribute("aria-pressed", active);
    changeText(card.firstChild.children[1], envName(row.id));
    if (!visible || visible[i]) {
      visibleCards.push({ card, row });
      drawRow(card, row);
    }
  });
}

function setView(size) {
  pageSize = size;
  for (const button of $("view-modes").children)
    button.setAttribute("aria-pressed", Number(button.dataset.size) === size);
  const index = frame?.envs.findIndex(row => row.id === selected);
  page = Math.floor(Math.max(0, index || 0) / size);
  renderScenes();
  $("scene-grid").scrollTop = 0;
  $("scene-grid").querySelector(".selected")?.scrollIntoView({ block: "nearest" });
}

function badge(value) {
  const [label, style] = outcome[value] || ["未知", ""];
  const badgeNode = node("span", `env-status ${style}`);
  badgeNode.append(
    node("i", "dot", ""),
    node("span", "", value === 0 && frame?.status !== "running" ? "未终止" : label),
  );
  return badgeNode;
}

function detailRow(label, value) {
  const row = node("div", "inspect-row");
  row.append(node("span", "", label), node("code", "", value));
  return row;
}

function signalRange(i, max) {
  return i === 0 && run.scene.type === "fixed_circle" ? 10 : max;
}

function meter(bipolar = true) {
  const bar = node("span", bipolar ? "meter bi" : "meter");
  bar.append(node("i"));
  return bar;
}

function updateMeter(bar, value, limit) {
  const center = bar.classList.contains("bi") ? 50 : 0;
  const width = (100 - center) * Math.min(Math.abs(value || 0) / limit, 1);
  bar.firstChild.style.left = (value < 0 ? center - width : center) + "%";
  bar.firstChild.style.width = width + "%";
  bar.firstChild.classList.toggle("minus", value < 0);
}

function changeTab(key) {
  tab = key;
  renderInspector();
  $("inspector")
    .querySelector(".inspect-tabs [aria-pressed='true'], .inspect-tabs select.active")
    ?.focus({ preventScroll: true });
}

function inspectorStructure() {
  const panel = $("inspector");
  const layout = run.id + "/" + run.task + "/" + tab;
  if (panel.dataset.layout === layout) return;
  panel.dataset.layout = layout;
  const values = node("div", "inspect-quick");
  for (const label of ["单步奖励", "回合累计回报"]) {
    const readout = node("div", "readout");
    readout.append(node("span", "", label), node("strong"));
    values.append(readout);
  }
  const tabs = node("div", "inspect-tabs");
  const direct = { quick: "概览", action: "控制", rewards: "奖励", tracking: "跟踪", state: "车身" };
  for (const [key, label] of Object.entries(direct)) {
    if (key !== "quick" && !run.groups[key]) continue;
    const control = button(label, () => changeTab(key));
    control.setAttribute("aria-pressed", tab === key);
    tabs.append(control);
  }
  const more = node("select", direct[tab] ? "" : "active");
  more.setAttribute("aria-label", "更多信号组");
  more.append(new Option("更多", ""));
  more.firstChild.disabled = true;
  for (const [key, group] of Object.entries(run.groups)) {
    if (!direct[key]) more.append(new Option(shortGroups[key] || group.label, key));
  }
  more.value = direct[tab] ? "" : tab;
  more.addEventListener("change", () => changeTab(more.value));
  if (more.options.length > 1) tabs.append(more);
  const list = node("div", "details-list" + (tab === "quick" ? " quick" : ""));
  if (tab === "quick") {
    quick.forEach(([, , label, unit, max], i) => {
      const row = detailRow(label, "");
      const bar = meter(i !== 0);
      bar.title = `显示范围 ${i ? "±" : "0 – "}${signalRange(i, max)} ${unit}`;
      row.insertBefore(bar, row.lastChild);
      row.lastChild.append(node("span"), node("small", "", unit));
      list.append(row);
    });
  } else {
    let previous;
    for (const name of run.groups[tab].columns) {
      let label = labelOf(name);
      if (tab === "rewards") {
        const [group, term] = parseReward(name);
        if (group !== previous) {
          const title = node("div", "group-title", rewardGroups[group] || group);
          title.dataset.group = group;
          list.append(title);
        }
        label = term;
        previous = group;
      }
      const row = detailRow(label, "—");
      row.title = name;
      list.append(row);
    }
  }
  panel.replaceChildren(values, tabs, list);
}

function renderInspector(row = selectedRow()) {
  const panel = $("inspector");
  changeText($("inspect-id"), row ? envName(row.id) : "—");
  if (!row) {
    $("env-status").replaceChildren();
    panel.dataset.layout = "";
    panel.replaceChildren(node("div", "empty", "等待环境信号"));
    return;
  }
  const status = $("env-status");
  const statusKey = row.outcome + "/" + frame.status;
  if (!status.firstChild || status.dataset.key !== statusKey) {
    status.dataset.key = statusKey;
    status.replaceChildren(badge(row.outcome));
  }
  if (tab !== "quick" && !run.groups[tab]) tab = "quick";
  inspectorStructure();
  const [values, , list] = panel.children;
  [row.reward, row.return].forEach((value, i) => {
    const target = values.children[i].lastChild;
    changeText(target, signed(value));
    target.className = value < 0 ? "negative" : i === 0 ? "positive" : "";
  });
  if (tab === "quick") {
    quick.forEach(([group, key, , , max], i) => {
      const item = list.children[i];
      const value = signal(row, group, key);
      changeText(item.lastChild.firstChild, fmt(value, i ? 3 : 2));
      updateMeter(item.children[1], value, signalRange(i, max));
    });
  } else {
    list.querySelectorAll(".inspect-row").forEach((item, i) => {
      const value = row[tab]?.[i];
      changeText(item.lastChild, fmt(value, 4));
      if (tab === "rewards") item.lastChild.className = value < 0 ? "negative" : value > 0 ? "positive" : "";
    });
  }
}

function renderBreakdown() {
  const panel = $("breakdown");
  const names = run.groups.rewards?.columns;
  const rows = $("reward-scope").value === "sample" ? frame?.envs : [selectedRow()].filter(Boolean);
  if (!names || !rows?.length) {
    panel.dataset.layout = "";
    panel.replaceChildren(
      node("div", "empty", names ? "等待采样" : "此运行未记录奖励分项。新训练开启 --workbench 后可查看。"),
    );
    return;
  }
  const totals = {};
  names.forEach((name, i) => {
    const [group] = parseReward(name);
    const value = rows.reduce((sum, row) => sum + (row.rewards?.[i] || 0), 0) / rows.length;
    totals[group] = (totals[group] || 0) + value;
  });
  const layout = Object.keys(totals).join(",");
  if (panel.dataset.layout !== layout) {
    panel.dataset.layout = layout;
    const total = node("div", "reward-total");
    total.append(node("span"), node("b"));
    panel.replaceChildren(total);
    for (const key in totals) {
      const item = button(
        "",
        () => {
          $("reward-scope").value = "selected";
          renderBreakdown();
          changeTab("rewards");
          const list = $("inspector").lastChild;
          const target = Array.from(list.querySelectorAll(".group-title")).find(
            title => title.dataset.group === key,
          );
          if (target) list.scrollTop = target.offsetTop - list.firstChild.offsetTop;
          $("inspect-heading").closest(".panel").scrollIntoView({ block: "nearest" });
        },
        "reward-row",
      );
      item.title = "查看当前环境的加权子项";
      item.append(node("span", "", rewardGroups[key] || key), meter(), node("strong"));
      panel.append(item);
    }
  }
  const values = Object.values(totals);
  const max = Math.max(0.001, ...values.map(Math.abs));
  const total = values.reduce((sum, value) => sum + value, 0);
  changeText(
    panel.firstChild.firstChild,
    $("reward-scope").value === "sample" ? `${rows.length} 个环境 · 单步均值` : envName(selected) + " · 单步奖励",
  );
  changeText(panel.firstChild.lastChild, signed(total));
  panel.firstChild.lastChild.className = total < 0 ? "negative" : "positive";
  values.forEach((value, i) => {
    const item = panel.children[i + 1];
    updateMeter(item.children[1], value, max);
    item.lastChild.className = value < 0 ? "negative" : value > 0 ? "positive" : "";
    changeText(item.lastChild, (value > 0 ? "+" : "") + fmt(value, 4));
  });
}

function selectEnv(id) {
  const index = frame?.envs.findIndex(row => row.id === id) ?? -1;
  if (index < 0) return;
  selected = id;
  page = Math.floor(index / pageSize);
  renderScenes();
  renderInspector();
  renderBreakdown();
  renderChart();
}

function stepPage(delta) {
  page += delta;
  const first = frame?.envs[page * pageSize];
  if (first) selectEnv(first.id);
}

let localMetrics = {};

function renderChartControls() {
  localMetrics = signalMetrics(run, signal);
  if (!run.metrics[metric] && !localMetrics[metric]) metric = "mean_reward";
  const controls = $("chart-controls");
  controls.replaceChildren();
  function choose(key) {
    metric = key;
    renderChartControls();
    renderChart();
  }
  const extra = node("select");
  extra.setAttribute("aria-label", "其他训练指标");
  extra.append(new Option("更多", ""));
  extra.firstChild.disabled = true;
  const main = { mean_reward: "单步奖励", episode_return: "回合回报", success_rate: "成功率" };
  for (const [key, info] of Object.entries(run.metrics)) {
    if (!main[key]) {
      extra.append(new Option(info.label, key));
      continue;
    }
    const item = button(main[key], () => choose(key));
    item.setAttribute("aria-pressed", metric === key);
    controls.append(item);
  }
  const group = node("optgroup");
  group.label = "当前环境 · 本回合";
  for (const [key, info] of Object.entries(localMetrics)) group.append(new Option(info.label, key));
  extra.append(group);
  if (extra.options.length > 1) {
    extra.value = main[metric] ? "" : metric;
    extra.style.width = main[metric] ? "67px" : "112px";
    extra.classList.toggle("active", !main[metric]);
    extra.addEventListener("change", () => choose(extra.value));
    controls.append(extra);
  }
}

function renderChart() {
  const limit = Number($("window").value);
  const spec = localMetrics[metric] || run.metrics[metric];
  let history = (frame?.history || []).slice(-limit);
  let caption = spec.label;
  if (spec.read) {
    const sample = selectedRow();
    history = [];
    // Never interpolate over a reset, a missing sample, or a future replay frame.
    for (let i = snapshots.indexOf(frame); sample && i >= 0 && history.length < limit; i--) {
      const row = snapshots[i].envs.find(item => item.id === selected);
      if (row?.episode !== sample.episode) break;
      history.push({ step: snapshots[i].global_step, [metric]: spec.read(row) });
    }
    history.reverse();
    if (sample) caption = `${envName(selected)} · 回合 ${sample.episode} · ${spec.label}`;
  }
  const latest = history.findLast(p => Number.isFinite(p[metric]));
  changeText($("chart-caption"), `${caption}  ${formatMetric(metric, latest?.[metric])}  ·  全局采样步数`);
  plot(history, metric, spec.label);
}

function filteredRecords() {
  const filter = $("record-env").value,
    result = $("outcome-filter").value;
  return records.filter(
    ({ row }) =>
      (!filter || row.id === Number(filter)) &&
      (!result || (result === "terminal" ? row.outcome !== 0 : row.outcome === Number(result))),
  );
}

function recordFilterOptions() {
  const selector = $("record-env");
  const value = selector.value;
  const ids = [...new Set(records.map(record => record.row.id))].sort((a, b) => a - b);
  const key = ids.join(",");
  if (selector.dataset.ids === key) return;
  selector.dataset.ids = key;
  selector.replaceChildren(new Option("全部环境", ""), ...ids.map(id => new Option(envName(id), id)));
  selector.value = ids.includes(Number(value)) && value !== "" ? value : "";
}

function renderRecords() {
  const filtered = filteredRecords();
  const pages = Math.max(1, Math.ceil(filtered.length / rowsPerPage));
  recordPage = Math.min(pages - 1, Math.max(0, recordPage));
  const end = filtered.length - recordPage * rowsPerPage;
  const latest = filtered.slice(Math.max(0, end - rowsPerPage), end).reverse();
  changeText($("record-count"), `匹配 ${count(filtered.length)} / ${count(records.length)} 条`);
  changeText($("records-page"), `${recordPage + 1} / ${pages}`);
  $("records-prev").disabled = recordPage === 0;
  $("records-next").disabled = recordPage === pages - 1;
  $("export").disabled = !filtered.length;
  const body = $("record-body");
  if (!latest.length) {
    const tr = node("tr");
    const td = node("td", "empty", "暂无匹配的采样帧");
    td.colSpan = 9;
    tr.append(td);
    body.replaceChildren(tr);
    return;
  }
  body.replaceChildren(
    ...latest.map(({ step, row }) => {
      const tr = node("tr");
      const env = node("td");
      const index = snapshots.findIndex(s => s.global_step === step && s.envs.includes(row));
      if (index >= 0) {
        env.append(
          button(envName(row.id), () => {
            review(index);
            selectEnv(row.id);
            $("scenes").scrollIntoView({ block: "start" });
          }),
        );
      } else {
        env.textContent = envName(row.id);
      }
      const state = node("td");
      state.append(badge(row.outcome));
      tr.append(
        node("td", "", count(step)),
        env,
        ...[
          fmt(signal(row, "diagnostics", "speed_m_s")),
          fmt(signal(row, "diagnostics", "sideslip_rad")),
          fmt(signal(row, "action", "steer_rad"), 3),
          fmt(signal(row, "tyre", "D")),
          signed(row.reward),
          signed(row.return),
        ].map(value => node("td", "", value)),
        state,
      );
      return tr;
    }),
  );
}

function exportCSV() {
  const groups = Object.entries(run.groups);
  const header = [
    "global_step",
    "environment_id",
    "episode",
    "episode_step",
    "reward",
    "episode_return",
    "outcome",
    ...groups.flatMap(([group, spec]) => spec.columns.map(column => `${group}.${column}`)),
  ];
  const values = filteredRecords().map(({ step, row }) => [
    step,
    row.id,
    row.episode,
    row.episode_step,
    row.reward,
    row.return,
    row.outcome,
    ...groups.flatMap(([name, spec]) => spec.columns.map((_, i) => row[name]?.[i])),
  ]);
  const encode = value => '"' + String(value ?? "").replaceAll('"', '""') + '"';
  const csv = [header, ...values].map(row => row.map(encode).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = node("a");
  link.href = url;
  link.download = `vehicle-samples-${run.algorithm}-${run.id}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderSettings() {
  const domain = run.features.domain_randomization;
  const options = [
    ["轮胎域随机化", featureName(domain)],
    ["随机力扰动", run.features.stochastic_force ? "已启用" : "关闭"],
    ["对抗扰动", run.features.adversarial ? (run.features.adv_groups || "已启用").toUpperCase() : "关闭"],
    ["场景 · 车型", `${run.scene.label} · ${run.preset}`],
  ];
  $("run-settings").replaceChildren(
    ...options.map(([label, value]) => {
      const item = node("div", "setting");
      item.append(node("span", "", label), node("strong", "", value));
      return item;
    }),
  );
}

function renderArchitecture() {
  const isDemo = run.id === "demo";
  $("architecture-subtitle").textContent = isDemo
    ? "交互演示由浏览器生成"
    : `${run.device} · 仿真步长 ${run.dt} s · 遥测间隔 ${run.period} s`;
  const stages = isDemo
    ? [
        [run.algorithm.toUpperCase(), "演示标签"],
        [run.scene.label, `${run.num_envs} 个生成环境`],
        ["随机抽样", "浏览器快照"],
        ["工作台", "场景和信号"],
      ]
    : [
        [run.algorithm.toUpperCase(), "训练策略"],
        [run.scene.label, `${run.num_envs} 个并行环境`],
        ["随机抽样", "复位前快照"],
        ["工作台", "SSH 端口转发"],
      ];
  const pipeline = [];
  stages.forEach(([title, detail], i) => {
    if (i) pipeline.push(node("span", "pipeline-arrow", "›"));
    const part = node("div", "pipeline-node");
    part.append(node("strong", "", title), node("small", "", detail));
    pipeline.push(part);
  });
  $("pipeline").replaceChildren(...pipeline);
  renderSettings();
  const parameters = $("hyperparameters");
  parameters.replaceChildren();
  if (isDemo) {
    const control = node("input");
    control.type = "range";
    control.min = 0;
    control.max = 30;
    control.value = demo.domainPercent();
    const label = node("label");
    const output = node("output", "", `${control.value}%`);
    label.append(node("span", "", "演示域随机化幅度"), control, output);
    control.addEventListener("input", () => {
      demo.setDomain(Number(control.value) / 100);
      output.textContent = `${control.value}%`;
      renderSettings();
    });
    parameters.append(label);
  } else {
    const details = node("details");
    const list = node("div", "details-list");
    function showParameters(options, prefix = "") {
      for (const [key, value] of Object.entries(options)) {
        if (value && typeof value === "object" && !Array.isArray(value)) {
          showParameters(value, prefix + key + ".");
        } else {
          list.append(detailRow(prefix + key, JSON.stringify(value)));
        }
      }
    }
    showParameters(run.hyperparameters || {});
    for (const [key, value] of Object.entries(run.run_parameters || {}))
      list.append(detailRow(key, JSON.stringify(value)));
    details.append(node("summary", "", "算法与训练配置"), list);
    parameters.append(details);
  }
}

function render() {
  renderStatus();
  renderSummary();
  renderScenes();
  renderInspector();
  renderBreakdown();
  renderChart();
  recordFilterOptions();
  renderRecords();
}

function display(next) {
  frame = next;
  const index = frame.envs.findIndex(row => row.id === selected);
  if (index < 0) selected = frame.envs[0]?.id ?? null;
  page = index < 0 ? 0 : Math.floor(index / pageSize);
  render();
}

function useFrame(next) {
  if (next.version !== 1) return;
  const newRows = next.envs.map(row => row.id).join(",");
  const previous = snapshots.at(-1);
  if (
    previous &&
    next.global_step === previous.global_step &&
    newRows === previous.envs.map(row => row.id).join(",")
  ) {
    // A terminal status update can refer to the last sampled frame.
    previous.status = next.status;
    previous.metrics = next.metrics;
    previous.history = next.history;
    previous.final_global_step = next.final_global_step;
    next = previous;
  } else {
    const old = new Map(previous?.envs.map(row => [row.id, row]) || []);
    for (const row of next.envs) {
      if (!row.trail) {
        const prior = old.get(row.id),
          xy = poseOf(row).slice(0, 2);
        row.trail = prior?.episode === row.episode ? prior.trail.slice(-31) : [];
        if (xy.every(Number.isFinite)) row.trail.push(xy);
      }
      records.push({ step: next.global_step, row });
    }
    snapshots.push(next);
    if (snapshots.length > 300) snapshots.shift();
    if (records.length > recordLimit) records.splice(0, records.length - recordLimit);
    while (snapshots.length > 1 && snapshots[0].global_step < records[0]?.step) snapshots.shift();
  }
  if (pendingResample && (pendingResample.rows !== newRows || next.status !== "running")) pendingResample = null;
  display(next);
}

function seek(index) {
  if (!snapshots[index]) return;
  $("playhead").value = index;
  changeText($("frame-step"), `${count(snapshots[index].global_step)} 步`);
  display(snapshots[index]);
}

function resetClock(step) {
  lastSample = performance.now();
  playback.reset(step, lastSample);
  lastPaint = 0;
}

function sampleDemo() {
  lastSample = playback.lastTime;
  useFrame(demo.frame(Math.floor(playback.step)));
}

function paintDemo() {
  const step = Math.floor(playback.step);
  let inspected;
  for (const { card, row } of visibleCards) {
    const current = demo.sample(row.id, step);
    drawRow(card, current);
    if (row.id === selected) inspected = current;
  }
  if (selected !== null) renderInspector(inspected || demo.sample(selected, step));
}

function playbackControls() {
  const label = reviewing ? (run.id === "demo" ? "继续演示" : "返回最新") : "暂停画面";
  for (const control of [$("pause"), $("scene-pause")]) {
    control.setAttribute("aria-pressed", reviewing);
    control.setAttribute("aria-label", label);
    control.title = reviewing ? label : "暂停浏览器画面，训练将继续运行";
    control.replaceChildren(icon(reviewing ? "play" : "pause"));
  }
  $("pause").append(label);
  $("timeline").hidden = !reviewing;
  $("playhead").max = Math.max(0, snapshots.length - 1);
  $("replay").disabled = $("playhead").disabled = snapshots.length < 2;
  $("replay").replaceChildren(icon(replaying ? "pause" : "play"), replaying ? "暂停回放" : "回放");
  renderStatus();
}

function review(index, play = false) {
  reviewing = true;
  replaying = play;
  playbackControls();
  seek(index);
  resetClock(frame.step);
}

function togglePause() {
  if (!reviewing) {
    if (run.id === "demo") {
      playback.advance(performance.now(), run.dt);
      sampleDemo();
    }
    review(snapshots.length - 1);
  } else {
    reviewing = replaying = false;
    display(snapshots.at(-1));
    resetClock(frame.step);
    playbackControls();
  }
}

function toggleReplay() {
  const index = Number($("playhead").value);
  if (!replaying && index === snapshots.length - 1) {
    review(0, true);
    return;
  }
  replaying = !replaying;
  playback.lastTime = performance.now();
  playbackControls();
}

function paintReplay() {
  let index = Number($("playhead").value);
  while (snapshots[index + 1]?.step <= playback.step) index++;
  if (snapshots[index] !== frame) seek(index);
  const next = snapshots[index + 1];
  if (!next) {
    replaying = false;
    playbackControls();
    return;
  }
  // Only smooth short, contiguous segments on the canvas. Inspector values
  // and exported records remain the original samples, even while replaying.
  const span = next.step - frame.step;
  if (span <= 0 || span * run.dt > 1) return;
  const t = (playback.step - frame.step) / span;
  for (const { card, row } of visibleCards) {
    const end = next.envs.find(item => item.id === row.id);
    if (end?.episode !== row.episode || row.outcome) continue;
    const [x, y, yaw] = poseOf(row);
    const [u, v, heading] = poseOf(end);
    if (![x, y, yaw, u, v, heading].every(Number.isFinite)) continue;
    const turn = Math.atan2(Math.sin(heading - yaw), Math.cos(heading - yaw));
    const pose = [x + (u - x) * t, y + (v - y) * t, yaw + turn * t];
    drawScene(card.querySelector("canvas"), run, pose, [...row.trail, pose], {
      ...options,
      route: row.route,
      preview: row.preview,
      sampledPose: [x, y, yaw],
      focus: pageSize === 1,
    });
  }
}

function animate() {
  requestAnimationFrame(animate);
  if (document.hidden || (reviewing ? !replaying : run.id !== "demo")) return;
  const now = performance.now();
  playback.advance(now, run.dt);
  if (now - lastPaint < (pageSize === 1 ? 12 : pageSize === 4 ? 30 : 50)) return;
  lastPaint = now;
  if (replaying) paintReplay();
  else if (now - lastSample >= run.period * 1000) sampleDemo();
  else paintDemo();
}

document.addEventListener("visibilitychange", () => {
  // Ignore time in a background tab instead of jumping through entire episodes.
  playback.lastTime = performance.now();
});

function setSource(source) {
  reviewing = replaying = false;
  generation++;
  run = source;
  frame = null;
  etag = null;
  records = [];
  snapshots = [];
  recordPage = 0;
  pendingResample = null;
  selected = null;
  page = 0;
  tab = "quick";
  $("record-env").value = "";
  $("outcome-filter").value = "";
  $("inspector").dataset.layout = "";
  $("scene-tag").textContent = run.scene.label;
  $("algo-tag").textContent = run.algorithm.toUpperCase();
  $("source-hint").textContent = `${run.preset}  ·  ${run.vehicle_model.toUpperCase()}`;
  renderChartControls();
  renderArchitecture();
  if (run.id === "demo") useFrame(demo.frame());
  else render();
  resetClock(frame?.step ?? 0);
  playbackControls();
}

function optionsForRuns() {
  const algorithm = $("algorithm").value;
  return runs.filter(item => !algorithm || item.algorithm === algorithm);
}

function renderSources() {
  const algorithm = $("algorithm").value;
  const values = [...new Set([...knownAlgorithms, ...runs.map(item => item.algorithm)])];
  const algorithmKey = values.join(",");
  if ($("algorithm").dataset.key !== algorithmKey) {
    $("algorithm").dataset.key = algorithmKey;
    $("algorithm").replaceChildren(
      new Option(filterLabel(), ""),
      ...values.map(name => new Option(name.toUpperCase(), name)),
    );
    $("algorithm").value = algorithm;
  }
  const options = optionsForRuns();
  const key = options.map(item => item.id).join(",");
  const select = $("source");
  if (select.dataset.key !== key) {
    select.dataset.key = key;
    const group = node("optgroup");
    group.label = "训练运行";
    for (const item of options) {
      const date = new Date(item.created_at * 1000).toLocaleString("zh-CN", { hour12: false });
      const title = item.name && item.name !== "default" ? item.name : date;
      group.append(
        new Option(
          `${title} · ${item.scene.label} · ${item.algorithm.toUpperCase()}${title === date ? "" : " · " + date}`,
          item.id,
        ),
      );
    }
    const demos = node("optgroup");
    demos.label = "交互演示";
    for (const [task, label] of Object.entries(demo.tasks))
      demos.append(new Option("演示 · " + label, "demo:" + task));
    select.replaceChildren(demos);
    if (options.length) select.prepend(group);
  }
  select.value = run.id === "demo" ? "demo:" + run.task : run.id;
  select.title = select.selectedOptions[0]?.text || "";
}

async function refreshRuns() {
  try {
    const response = await fetch("api/v1/runs", { cache: "no-store" });
    if (!response.ok) throw new Error(response.status);
    const data = await response.json();
    if (data.version !== 1) throw new Error("API version");
    runs = data.runs;
    if (run.id === "demo") reachable = true;
    if (!manualSource && !reviewing && runs.length && (run.id === "demo" || runs[0].created_at > run.created_at)) {
      setSource(runs[0]);
    }
    renderSources();
  } catch {
    if (run.id !== "demo") reachable = false;
  }
  renderStatus();
  setTimeout(refreshRuns, 3000);
}

async function tick() {
  const request = generation;
  if (pendingResample && performance.now() - pendingResample.time > Math.max(run.period * 5000, 5000)) {
    pendingResample = null;
    message("重抽样未收到更新，请检查训练状态");
  }
  if (!reviewing && run.id !== "demo") {
    try {
      const headers = etag ? { "If-None-Match": etag } : {};
      const result = await fetch(`api/v1/runs/${run.id}/snapshot`, { headers, cache: "no-store" });
      if (request === generation) {
        if (result.ok) {
          const data = await result.json();
          if (request === generation && !reviewing) {
            reachable = true;
            etag = result.headers.get("etag");
            useFrame(data);
          }
        } else {
          reachable = result.status === 304 || (result.status === 404 && !frame);
        }
      }
    } catch {
      if (request === generation) reachable = false;
    }
    renderStatus();
  }
  setTimeout(tick, 500);
}

$("algorithm").addEventListener("change", () => {
  manualSource = true;
  const algorithm = $("algorithm").value;
  demo.setAlgorithm(algorithm);
  if (run.id === "demo" || (algorithm && run.algorithm !== algorithm)) setSource(optionsForRuns()[0] || demo.run);
  renderSources();
});

$("source").addEventListener("change", () => {
  manualSource = true;
  const key = $("source").value;
  if (key.startsWith("demo:")) demo.setTask(key.slice(5));
  setSource(runs.find(item => item.id === key) || demo.run);
  renderSources();
});
$("pause").addEventListener("click", togglePause);
$("scene-pause").addEventListener("click", togglePause);
$("replay").addEventListener("click", toggleReplay);
$("playhead").addEventListener("input", () => review(Number($("playhead").value)));
$("playback-rate").addEventListener("change", event => {
  if (event.target.value === "live") {
    if (reviewing) togglePause();
    return;
  }
  if (replaying || (!reviewing && run.id === "demo")) playback.advance(performance.now(), run.dt);
  playback.rate = Number(event.target.value);
  if (!reviewing && run.id !== "demo") review(0, true);
});

$("resample").addEventListener("click", async () => {
  if (run.id === "demo") {
    demo.resample();
    playback.advance(performance.now(), run.dt);
    sampleDemo();
    message("已重新抽取 100 个演示环境");
    return;
  }
  if (frame.envs.length === run.num_envs) {
    message("当前样本已覆盖全部环境");
    return;
  }
  const request = generation;
  pendingResample = { rows: frame.envs.map(row => row.id).join(","), time: performance.now() };
  renderStatus();
  try {
    const response = await fetch(`api/v1/runs/${run.id}/resample`, {
      method: "POST",
      headers: { "X-Workbench": "1" },
    });
    if (!response.ok) throw new Error(response.status);
    if (generation === request) message("已请求重抽样，等待训练快照");
  } catch {
    if (generation === request) {
      pendingResample = null;
      renderStatus();
      message("训练暂时无法响应重抽样");
    }
  }
});

let pendingDraw;
$("scene-grid").addEventListener(
  "scroll",
  () => {
    if (pageSize !== 100 || pendingDraw) return;
    pendingDraw = requestAnimationFrame(() => {
      pendingDraw = null;
      renderScenes();
    });
  },
  { passive: true },
);
$("view-modes").addEventListener("click", event => {
  const target = event.target.closest("button");
  if (target) setView(Number(target.dataset.size));
});
$("env-select").addEventListener("change", () => {
  selectEnv(Number($("env-select").value));
  $("scene-grid").querySelector(".selected")?.scrollIntoView({ block: "nearest" });
});
for (const key of ["trail", "reference"]) {
  $(key).addEventListener("click", () => {
    options[key] = !options[key];
    $(key).setAttribute("aria-pressed", options[key]);
    renderScenes();
  });
}
$("expand").addEventListener("click", () => {
  const full = $("scenes").classList.toggle("expanded");
  $("expand").replaceChildren(icon(full ? "collapse" : "expand"));
  $("expand").title = full ? "退出放大 (Esc)" : "放大仿真视图";
  $("expand").setAttribute("aria-label", $("expand").title);
  document.querySelector(".topbar").inert = full;
  for (const item of document.querySelectorAll("main > :not(.workspace),.inspector-panel")) item.inert = full;
  renderScenes();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("scenes").classList.contains("expanded")) $("expand").click();
});
$("prev").addEventListener("click", () => stepPage(-1));
$("next").addEventListener("click", () => stepPage(1));
$("reward-scope").addEventListener("change", renderBreakdown);
$("window").addEventListener("change", renderChart);
$("smooth").addEventListener("change", renderChart);
for (const name of ["record-env", "outcome-filter"]) {
  $(name).addEventListener("change", () => {
    recordPage = 0;
    renderRecords();
  });
}
function showPage(delta) {
  if (!reviewing && snapshots.length) togglePause();
  recordPage += delta;
  renderRecords();
  document.querySelector(".table-scroll").scrollTop = 0;
}
$("records-prev").addEventListener("click", () => showPage(-1));
$("records-next").addEventListener("click", () => showPage(1));
$("export").addEventListener("click", exportCSV);

const links = [...document.querySelectorAll("nav a")];
function updateNavigation() {
  const bottom = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 3;
  const requested = links.find(link => link.hash === location.hash);
  const visible = links.findLast(link => $(link.hash.slice(1)).getBoundingClientRect().top < 130);
  const target = bottom
    ? requested && $(requested.hash.slice(1)).getBoundingClientRect().top >= 0
      ? requested
      : links.at(-1)
    : visible || links[0];
  for (const link of links) {
    link.classList.toggle("active", link === target);
    if (link === target) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", updateNavigation, { passive: true });
window.addEventListener("hashchange", updateNavigation);

function setTheme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  $("theme").replaceChildren(icon(dark ? "sun" : "moon"));
  $("theme").title = dark ? "切换浅色模式" : "切换深色模式";
  $("theme").setAttribute("aria-label", $("theme").title);
}
$("theme").addEventListener("click", () => {
  const dark = !document.documentElement.classList.contains("dark");
  setTheme(dark);
  try {
    localStorage.setItem("vehicle-theme", dark ? "dark" : "light");
  } catch {}
  renderSummary();
  renderChart();
});
try {
  setTheme(localStorage.getItem("vehicle-theme") === "dark");
} catch {}
const resize = new ResizeObserver(() => {
  renderSummary();
  renderScenes();
  renderChart();
});
resize.observe($("scene-grid"));
resize.observe($("return-plot"));
resize.observe($("mean-spark"));

setSource(demo.run);
renderSources();
refreshRuns();
updateNavigation();
requestAnimationFrame(animate);
setTimeout(tick, 250);
