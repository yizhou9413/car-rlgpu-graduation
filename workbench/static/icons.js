const paths = {
  grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  dense: "M3 3h18v18H3z M9 3v18 M15 3v18 M3 9h18 M3 15h18",
  single: "M3 3h18v18H3z",
  trend: "M3 3v18h18 M6 15l5-6 4 3 6-8",
  table: "M4 3h16q1 0 1 1v16q0 1-1 1H4q-1 0-1-1V4q0-1 1-1Z M3 9h18 M3 15h18 M10 9v12",
  settings: "M3 6h9m5 0h4M3 12h4m5 0h9M3 18h11m5 0h2 M12 4h5v4h-5z M7 10h5v4H7z M14 16h5v4h-5z",
  moon: "M20.5 14A9 9 0 0 1 10 3.5a9 9 0 1 0 10.5 10.5Z",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l2 2m12 12 2 2M20 4l-2 2M6 18l-2 2",
  pause: "M6 4h3v16H6zM15 4h3v16h-3z",
  play: "M6 3l14 9-14 9z",
  shuffle: "M3 6h2c6 0 7 12 13 12h3m-3-3 3 3-3 3M3 18h2q3 0 5-4m4-5q2-3 4-3h3m-3-3 3 3-3 3",
  steps: "M4 20V13h3v7z M11 20V8h3v12z M18 20V3h3v17z",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  flag: "M5 21V4q4-3 8 0t7 0v10q-3 3-7 0t-8 0",
  layers: "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
  expand: "M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6",
  collapse: "M9 3v6H3m12-6v6h6M3 15h6v6m6 0v-6h6",
  left: "M15 6l-6 6 6 6",
  right: "M9 6l6 6-6 6",
  breakdown: "M10 3a9 9 0 1 0 11 11H10z M14 2a9 9 0 0 1 8 8h-8z",
  download: "M4 16v5h16v-5 M12 3v13m-5-5 5 5 5-5",
};

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "ico");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", paths[name]);
  svg.append(path);
  return svg;
}

for (const item of document.querySelectorAll("[data-icon]")) item.prepend(icon(item.dataset.icon));
