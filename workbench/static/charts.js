import { surface } from "./scenes.js";

const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 2 });
const css = name =>
  getComputedStyle(document.documentElement)
    .getPropertyValue("--" + name)
    .trim();

function line(ctx, points, bottom, color, weight, fill) {
  ctx.beginPath();
  for (const p of points) ctx.lineTo(...p);
  ctx.strokeStyle = color;
  ctx.lineWidth = weight;
  ctx.lineJoin = "round";
  ctx.stroke();
  if (fill) {
    ctx.lineTo(points.at(-1)[0], bottom);
    ctx.lineTo(points[0][0], bottom);
    const fade = ctx.createLinearGradient(0, 0, 0, bottom);
    fade.addColorStop(0, color + "40");
    fade.addColorStop(1, color + "03");
    ctx.fillStyle = fade;
    ctx.fill();
  }
}

export function spark(canvas, data, theme) {
  const view = surface(canvas);
  if (!view || data.length < 2) return;
  const { ctx, width, height } = view;
  const lo = Math.min(...data),
    hi = Math.max(...data);
  const points = data.map((n, i) => [
    (i * width) / (data.length - 1),
    hi === lo ? height / 2 : 3 + ((hi - n) * (height - 9)) / (hi - lo),
  ]);
  line(ctx, points, height, css(theme), 1.8, true);
}

export function formatMetric(key, value) {
  if (!Number.isFinite(value)) return "—";
  if (key.endsWith("_rate")) return (100 * value).toFixed(1) + "%";
  return value.toLocaleString("zh-CN", { maximumFractionDigits: 3 });
}

export function chart(canvas, tooltip) {
  let history = [],
    key,
    label,
    cursor = null,
    data = [];
  function draw() {
    const view = surface(canvas);
    tooltip.hidden = true;
    if (!view) return;
    const { ctx, width, height } = view;
    const color = css(key === "episode_return" ? "blue" : "brand");
    const rate = key.endsWith("_rate");
    const left = rate ? 60 : 54,
      right = width - 24,
      top = 12,
      bottom = height - 24;
    const smooth = document.getElementById("smooth").checked;
    ctx.font = "11px Consolas,monospace";
    ctx.fillStyle = css("soft");
    if (!data.length) {
      ctx.textAlign = "center";
      ctx.fillText(history.length ? "等待回合结束" : "等待首个采样窗口", width / 2, height / 2);
      return;
    }
    const first = history[0].step,
      last = history.at(-1).step;
    const values = data.map(d => d[key]);
    let min = Math.min(...values),
      max = Math.max(...values);
    const padding = Math.max(0.001, (max - min) * 0.12, max === min ? Math.abs(max) * 0.025 : 0);
    min -= padding;
    max += padding;
    if (rate) {
      min = Math.max(min, 0);
      max = Math.min(max, 1);
    }
    const x = step =>
      first === last ? (left + right) / 2 : left + ((step - first) * (right - left)) / (last - first);
    const y = value => bottom - ((value - min) * (bottom - top)) / (max - min);
    ctx.strokeStyle = css("grid");
    ctx.textAlign = "right";
    ctx.setLineDash([3, 4]);
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const value = min + ((max - min) * i) / 4;
      ctx.beginPath();
      ctx.moveTo(left, y(value));
      ctx.lineTo(right, y(value));
      ctx.stroke();
      const text = rate
        ? (value * 100).toFixed(1) + "%"
        : Math.abs(value) > 9999
          ? compact.format(value)
          : Number(value.toFixed(max - min < 0.1 ? 3 : 2)).toString();
      ctx.fillText(text, left - 8, y(value) + 4);
    }
    ctx.setLineDash([]);
    ctx.textAlign = "center";
    const divisions = Math.max(2, Math.floor((right - left) / 100));
    for (let i = 0; i <= divisions; i++) {
      const step = Math.round(first + ((last - first) * i) / divisions);
      ctx.fillText(compact.format(step), x(step), bottom + 18);
      if (first === last) break;
    }
    let average = values[0];
    const raw = [],
      trend = [];
    for (const point of data) {
      average = 0.25 * point[key] + 0.75 * average;
      point.average = average;
      point.x = x(point.step);
      raw.push([point.x, y(point[key])]);
      trend.push([point.x, y(point.average)]);
    }
    if (smooth) line(ctx, raw, bottom, color + "62", 1.35, false);
    line(ctx, smooth ? trend : raw, bottom, color, 2.1, true);
    let index = data.length - 1;
    if (cursor !== null) {
      index = data.reduce((best, p, i) => (Math.abs(p.x - cursor) < Math.abs(data[best].x - cursor) ? i : best), 0);
      const p = data[index];
      ctx.strokeStyle = css("soft");
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(p.x, top);
      ctx.lineTo(p.x, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      tooltip.textContent =
        `全局步  ${p.step.toLocaleString("zh-CN")}\n${label}  ${formatMetric(key, p[key])}` +
        (smooth ? `\n平滑值  ${formatMetric(key, p.average)}` : "");
      tooltip.hidden = false;
      tooltip.style.left =
        Math.max(0, p.x + tooltip.offsetWidth + 15 < width ? p.x + 12 : p.x - tooltip.offsetWidth - 12) + "px";
      tooltip.style.top = "12px";
    }
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(...(smooth ? trend : raw)[index], 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = css("paper");
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  canvas.addEventListener("pointermove", event => {
    cursor = event.offsetX;
    draw();
  });
  function clear() {
    cursor = null;
    draw();
  }
  canvas.addEventListener("pointerleave", clear);
  canvas.addEventListener("blur", clear);
  canvas.addEventListener("keydown", event => {
    if (!data.length) return;
    if (event.key === "Escape") return clear();
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const i = cursor === null ? data.length - 1 : data.findIndex(p => p.x >= cursor);
    cursor = data[Math.min(data.length - 1, Math.max(0, i + (event.key === "ArrowLeft" ? -1 : 1)))].x;
    draw();
  });
  return (points, metric, title) => {
    if (metric !== key) cursor = null;
    key = metric;
    label = title;
    history = points;
    data = points.filter(p => Number.isFinite(p[key])).map(p => ({ ...p }));
    draw();
  };
}
