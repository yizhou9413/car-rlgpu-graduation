const mono = 'Consolas,"Liberation Mono",monospace';
const tau = Math.PI * 2;

// Use elapsed time for a single environment. Keep sub-step precision between
// animation frames so rendering, network polling and batch size cannot set the pace.
export class PlaybackClock {
  rate = 1;
  step = 0;
  lastTime = 0;

  reset(step, now) {
    this.step = step;
    this.lastTime = now;
  }

  advance(now, dt) {
    this.step += ((now - this.lastTime) * this.rate) / (1000 * dt);
    this.lastTime = now;
  }
}

export function surface(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  if (!(width && height)) return null;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(width * ratio),
    pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

function stroke(ctx, path, color, width = 1, dash = []) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke(path);
  ctx.setLineDash([]);
}

function path(points) {
  const line = new Path2D();
  for (const point of points) line.lineTo(...point);
  return line;
}

function grid({ ctx, width: w, height: h }, focus) {
  const spacing = focus ? 32 : 18;
  const glow = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, Math.max(w * 0.58, h * 0.8));
  glow.addColorStop(0, "#223c4b");
  glow.addColorStop(0.62, "#172a39");
  glow.addColorStop(1, "#111f2d");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, w, h);
  const lines = new Path2D();
  for (let x = (w / 2) % spacing; x < w; x += spacing) {
    lines.moveTo(x, 0);
    lines.lineTo(x, h);
    for (let y = (h / 2) % spacing; y < h; y += spacing) {
      ctx.fillStyle = "#a0d0df30";
      ctx.fillRect(x - 0.8, y - 0.8, 1.6, 1.6);
    }
  }
  for (let y = (h / 2) % spacing; y < h; y += spacing) {
    lines.moveTo(0, y);
    lines.lineTo(w, y);
  }
  stroke(ctx, lines, "#8fb7cb16");
}

function ruler({ ctx, width: w, height: h }, scale) {
  const length = [100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1].find(x => x * scale <= Math.min(w / 5, 72)) || 0.1;
  const right = w - 20,
    left = right - length * scale,
    y = h - 20;
  stroke(
    ctx,
    path([
      [left, y - 4],
      [left, y],
      [right, y],
      [right, y - 4],
    ]),
    "#98b0c0",
  );
  ctx.font = "11px " + mono;
  ctx.textAlign = "center";
  ctx.fillStyle = "#c3d4e1";
  ctx.fillText(length + " m", (right + left) / 2, y - 9);
}

function fixedCircle(view, scene, { focus, reference }) {
  const { ctx, width: w, height: h } = view;
  const cx = w / 2,
    cy = h / 2,
    r = Math.min(w * (focus && w < 410 ? 0.245 : 0.32), h * (focus ? 0.345 : 0.315));
  const sx = r / scene.radius;
  const project = ([x, y]) => [cx + (x - scene.center[0]) * sx, cy - (y - scene.center[1]) * sx];
  const ring = k => {
    const arc = new Path2D();
    arc.arc(cx, cy, k * r, 0, tau);
    return arc;
  };
  ctx.save();
  ctx.shadowBlur = 13;
  ctx.shadowColor = "#061623b0";
  stroke(ctx, ring(1), "#0d1a24", 0.68 * r);
  ctx.restore();
  stroke(ctx, ring(1), "#435260", 0.635 * r);
  stroke(ctx, ring(1), "#374756", 0.54 * r);
  for (const k of [0.81, 0.84, 1.13, 1.16]) stroke(ctx, ring(k), "#1e31453d", r * 0.026);
  for (const k of [0.69, 1.31]) {
    const curb = ring(k);
    const segment = (tau * r * k) / 64;
    stroke(ctx, curb, "#d4dfe3", 0.053 * r);
    stroke(ctx, curb, "#e06e58", 0.053 * r, [segment, segment]);
    stroke(ctx, ring(1 + (k - 1) * 0.84), "#d4dfe3b0", Math.max(0.7, r * 0.011));
  }
  if (reference) stroke(ctx, ring(1), "#e6eff5bf", focus ? 1.8 : 1, [r * 0.087, r * 0.064]);
  if (focus) {
    for (let i = 0; i < 4; i++) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate((i * Math.PI) / 2 + 0.3);
      ctx.translate(r * 1.18, 0);
      stroke(
        ctx,
        path([
          [-4, 4],
          [0, -2],
          [4, 4],
        ]),
        "#c7d8df77",
        1.7,
      );
      ctx.restore();
    }
    ctx.fillStyle = "#9cb6c7";
    ctx.font = "11px " + mono;
    ctx.textAlign = "center";
    ctx.fillText("R " + scene.radius.toFixed(2) + " m", cx, cy + 21);
    stroke(
      ctx,
      path([
        [cx - 6, cy],
        [cx + 6, cy],
      ]),
      "#86acbe",
    );
    stroke(
      ctx,
      path([
        [cx, cy - 6],
        [cx, cy + 6],
      ]),
      "#86acbe",
    );
    stroke(
      ctx,
      path([
        [cx + 5, cy - 5],
        [cx + r * 0.47, cy - r * 0.47],
      ]),
      "#9bbcce88",
      1,
      [3, 3],
    );
    ruler(view, sx);
  }
  return { project, sx, sy: sx };
}

function laneChange(view, scene, options) {
  const { ctx, width: w, height: h } = view;
  const { reference, lateral_limit: limit, finish_x: finish } = scene;
  const end = reference.at(-1)[0],
    ys = reference.map(point => point[1]);
  const lo = Math.min(...ys),
    hi = Math.max(...ys);
  const pad = options.focus ? Math.min(w * 0.055, 42) : 14;
  const sx = (w - 2 * pad) / end,
    sy = (h - (options.focus ? 119 : 60)) / (hi - lo + 2 * limit);
  const project = ([x, y]) => [pad + x * sx, h / 2 - (y - (hi + lo) / 2) * sy];
  const points = offset => reference.map(([x, y]) => project([x, y + offset]));
  const road = path([...points(limit), ...points(-limit).reverse()]);
  road.closePath();
  ctx.fillStyle = "#374756";
  ctx.fill(road);
  for (const edge of [limit, -limit]) {
    const line = path(points(edge));
    stroke(ctx, line, "#d9e4e8", options.focus ? 4 : 2);
    stroke(ctx, line, "#e06e58", options.focus ? 4 : 2, [10, 10]);
  }
  if (options.reference) stroke(ctx, path(points(0)), "#ebf4ffbd", options.focus ? 1.8 : 1, [8, 6]);
  const lastY = reference.at(-1)[1];
  stroke(ctx, path([project([finish, lastY - limit]), project([finish, lastY + limit])]), "#4ce3b5", 2.5, [4, 2]);
  if (options.focus) {
    ctx.font = "11px " + mono;
    ctx.fillStyle = "#bcd1de";
    ctx.textAlign = "right";
    ctx.fillText("Y ×" + (sy / sx).toFixed(1), w - 18, 26);
    ctx.fillStyle = "#72e4c5";
    ctx.fillText("FINISH", project([finish, 0])[0] + 6, project([0, lastY + limit])[1] - 9);
    if (w > 460) {
      ctx.fillStyle = "#a4bccc";
      ctx.textAlign = "center";
      for (let x = 10; x < end; x += 10) {
        const px = project([x, 0])[0];
        if (px > 120 && px < w - 110) ctx.fillText(x + " m", px, h - 36);
      }
    }
    ruler(view, sx);
  }
  return { project, sx, sy };
}

function drawTrail(ctx, project, points, focus) {
  if (points.length < 2) return;
  const trail = points.map(project);
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (focus) {
    ctx.shadowBlur = 10;
    ctx.shadowColor = "#00e5bb";
    stroke(ctx, path(trail), "#10edbd4d", 5);
    ctx.shadowBlur = 0;
  }
  for (let i = 1; i < trail.length; i++) {
    ctx.globalAlpha = 0.14 + (0.86 * i) / trail.length;
    stroke(ctx, path([trail[i - 1], trail[i]]), "#3bf3c4", focus ? 3.3 : 2);
  }
  ctx.restore();
}

// Draw in car coordinates with the nose along positive X.
function vehicle(ctx, scene, { project, sx, sy }, pose, focus) {
  if (!pose.every(Number.isFinite)) return;
  const size = Math.max(focus ? 29 : 14, scene.vehicle_length * sx * 1.42);
  ctx.save();
  ctx.translate(...project(pose));
  ctx.rotate(-Math.atan2(sy * Math.sin(pose[2]), sx * Math.cos(pose[2])));
  ctx.scale(size / 50, size / 50);
  function fill(shape, color) {
    ctx.fillStyle = color;
    ctx.fill(new Path2D(shape));
  }
  const light = ctx.createLinearGradient(23, 0, 54, 0);
  light.addColorStop(0, "#fffde18c");
  light.addColorStop(1, "#fffde100");
  for (const sign of [1, -1]) {
    ctx.save();
    ctx.scale(1, sign);
    fill("M22 5L54 1V18L22 9Z", light);
    ctx.restore();
  }
  ctx.shadowColor = "#030c18";
  ctx.shadowOffsetY = 2;
  ctx.shadowBlur = 5;
  const shell = "M-24-7 Q-24-10-19-11 L13-11 Q24-10 25-6 L25 6 Q24 10 13 11 L-19 11 Q-24 10-24 7Z";
  fill(shell, "#ffb622");
  ctx.shadowColor = "transparent";
  fill("M-22-8H16L23-5V5L16 8H-22Z", "#ffdb60");
  fill("M-16-7 Q-3-11 10-8L14-6V6L10 8Q-3 11-16 7L-18 5V-5Z", "#101f2e");
  fill("M5-7L10-7Q15 0 10 7L5 7Z", "#375467");
  fill("M-9-6L3-7Q6 0 3 7L-9 6Z", "#ffd244");
  fill("M-20-10H14V-9H-20Z", "#fff6c2");
  for (const sign of [1, -1]) {
    ctx.save();
    ctx.scale(1, sign);
    fill("M24 4L24 7L19 9Z", "#fff");
    fill("M-24 3H-22V9L-24 7Z", "#f25339");
    fill("M6 10L4 13H2L3 10Z", "#e49815");
    ctx.restore();
  }
  ctx.restore();
}

// A rolling plan belongs to a single environment and snapshot, never the run.
function trackingView(view, scene, route, pose, trail, options) {
  const { ctx, width, height } = view;
  grid(view, options.focus);
  if (!route?.length || !route.every(Number.isFinite)) return;
  const points = [];
  for (let i = 0; i < route.length; i += 2) points.push([route[i], route[i + 1]]);
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const scale = Math.min(width / (x1 - x0 + 10), height / (y1 - y0 + 14));
  const project = ([x, y]) => [width / 2 + (x - (x0 + x1) / 2) * scale, height / 2 - (y - (y0 + y1) / 2) * scale];
  const line = path(points.map(project));
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  stroke(ctx, line, "#374756", 2 * scene.lateral_limit * scale);
  if (options.reference) {
    stroke(ctx, line, "#ebf4ffbd", options.focus ? 1.8 : 1, [7, 6]);
    // Previews are ego-relative to the recorded pose even during replay.
    const [x, y, yaw] = options.sampledPose || pose;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const preview = options.preview;
    let previous = null;
    for (let i = 0; i < (preview?.length || 0); i += 7) {
      if (!preview[i + 6]) continue;
      const dx = preview[i], dy = preview[i + 1];
      const [px, py] = project([x + c * dx - s * dy, y + s * dx + c * dy]);
      ctx.beginPath();
      ctx.arc(px, py, options.focus ? 4 : 2, 0, tau);
      ctx.fillStyle = "#8bd6ff";
      ctx.fill();
      if (options.focus && (!previous || Math.hypot(previous[0] - px, previous[1] - py) > 46)) {
        ctx.font = "11px " + mono;
        ctx.textAlign = "center";
        ctx.fillText(Number(scene.preview_times_s[i / 7].toFixed(3)) + "s", px, py - 10);
        previous = [px, py];
      }
    }
  }
  if (options.trail) drawTrail(ctx, project, trail, options.focus);
  vehicle(ctx, scene, { project, sx: scale, sy: scale }, pose, options.focus);
  if (options.focus) ruler(view, scale);
}

const renderers = new Map([
  ["fixed_circle", fixedCircle],
  ["lane_change", laneChange],
]);

// The track does not move. Share its raster across equal-sized split views.
const tracks = new Map();
function trackFor(view, scene, options, render) {
  const { ctx, width, height } = view;
  const key = [width, height, ctx.canvas.width, ctx.canvas.height, options.focus, options.reference].join();
  const cached = tracks.get(key);
  if (cached?.scene === scene) return cached;
  const image = document.createElement("canvas");
  image.width = ctx.canvas.width;
  image.height = ctx.canvas.height;
  const background = { ctx: image.getContext("2d"), width, height };
  background.ctx.setTransform(ctx.getTransform());
  grid(background, options.focus);
  const entry = { scene, image, projection: render(background, scene, options) };
  if (tracks.size >= 4) tracks.delete(tracks.keys().next().value);
  tracks.set(key, entry);
  return entry;
}

export function drawScene(canvas, run, pose, trail, options) {
  const view = surface(canvas);
  if (!view) return;
  const { ctx, width, height } = view;
  ctx.save();
  const render = renderers.get(run.scene.type);
  if (run.scene.type === "trajectory_tracking") {
    trackingView(view, run.scene, options.route, pose, trail, options);
  } else if (render) {
    const { image, projection } = trackFor(view, run.scene, options, render);
    ctx.drawImage(image, 0, 0, width, height);
    if (options.trail) drawTrail(ctx, projection.project, trail, options.focus);
    vehicle(ctx, run.scene, projection, pose, options.focus);
  } else {
    ctx.fillStyle = "#c3d5e6";
    ctx.textAlign = "center";
    ctx.fillText("该环境暂无场景渲染器", width / 2, height / 2);
  }
  ctx.restore();
}
