"use strict";

const byId = (id) => document.getElementById(id);
const endpoint = byId("endpoint");
const traceRoute = "/diagnostics/trace";

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function setRequestFields() {
  for (const [group, visible] of [
    [byId("search-fields"), endpoint.value === "/search"],
    [byId("recommend-fields"), endpoint.value === "/recommend" || endpoint.value === traceRoute],
  ]) {
    group.hidden = !visible;
    for (const input of group.querySelectorAll("input")) input.disabled = !visible;
  }
}

function requestPath() {
  const params = new URLSearchParams();
  if (endpoint.value === "/search") params.set("q", byId("query").value.trim());
  if (endpoint.value === "/recommend" || endpoint.value === traceRoute) {
    params.set("track_id", byId("track-id").value.trim());
    params.set("k", byId("count").value);
    params.set("clean_only", String(byId("clean-only").checked));
    params.set("genre", byId("genre").value.trim());
    params.set("language", byId("language").value.trim());
  }
  return endpoint.value + (params.size ? "?" + params : "");
}

async function getResponse(path) {
  const start = performance.now();
  const response = await fetch(path, { cache: "no-store" });
  const bytes = await response.arrayBuffer();
  const elapsed = performance.now() - start;
  const text = new TextDecoder().decode(bytes);
  let payload;
  try {
    payload = JSON.parse(text);
  } catch {
    // Plain-text errors still belong in the raw response panel.
  }
  return { response, text, payload, bytes: bytes.byteLength, elapsed };
}

function formatMs(value) {
  return typeof value === "number" ? value.toFixed(3) + " ms" : "Unavailable";
}

function outputPanel(output) {
  const details = element("details");
  details.append(element("summary", "Stage output (JSON)"), element("pre", JSON.stringify(output, null, 2)));
  return details;
}

function barTable(title, items, unit, signed = false) {
  const details = element("details");
  details.open = !signed;
  details.append(element("summary", title));

  const table = element("table");
  const header = table.createTHead().insertRow();
  for (const label of ["Item", unit, "Relative scale"]) {
    const cell = element("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  const rows = table.createTBody();
  const maximum = Math.max(...items.map(([, value]) => Math.abs(value)), Number.EPSILON);
  for (const [name, value] of items) {
    const row = rows.insertRow();
    const label = element("th", name);
    label.scope = "row";
    row.append(label, element("td", value.toFixed(signed ? 5 : 3)));
    const cell = element("td", undefined, "bar-cell");
    const bar = element("span", undefined, signed ? "bar signed" : "bar");
    bar.setAttribute("aria-hidden", "true");
    const mark = element("i");
    const width = Math.abs(value) / maximum * (signed ? 50 : 100);
    mark.style.width = width + "%";
    mark.style.left = (signed ? (value < 0 ? 50 - width : 50) : 0) + "%";
    mark.classList.toggle("negative", value < 0);
    bar.append(mark);
    cell.append(bar);
    row.append(cell);
  }
  details.append(table);
  return details;
}

function renderStage(title, stage) {
  const panel = element("article", undefined, "stage");
  panel.append(element("h3", title), element("p", formatMs(stage.elapsed_ms), "muted"));
  if (stage.note) panel.append(element("p", stage.note));
  panel.append(outputPanel(stage.output));
  return panel;
}

function renderTrace(stages) {
  const container = byId("live-stages");
  const timing = stages.map((stage) => [stage.name, stage.elapsed_ms]);
  container.append(barTable("Server stage timings", timing, "Milliseconds"));
  for (const stage of stages) {
    const panel = renderStage(stage.name, stage);
    for (const [label, block] of [
      ["Audio embedding components", stage.output.audio_block],
      ["Playlist embedding components", stage.output.playlist_block],
    ]) {
      if (block?.length) {
        const values = block.map((value, index) => [String(index + 1), value]);
        panel.append(barTable(label, values, "Component value", true));
      }
    }
    const tracks = stage.output.recommendations;
    if (tracks?.length) {
      const distances = tracks.map((track, index) => [(index + 1) + ". " + track.track_name, track.audio_distance]);
      panel.append(barTable("Recommendation distances", distances, "Distance"));
    }
    container.append(panel);
  }
}

async function runRequest(event) {
  event.preventDefault();
  const path = requestPath();
  const send = byId("send");
  const status = byId("request-status");
  const metrics = byId("request-metrics");
  const responsePanel = byId("response-panel");
  const raw = byId("response");
  send.disabled = true;
  metrics.hidden = true;
  responsePanel.hidden = true;
  raw.textContent = "";
  byId("live-stages").replaceChildren();
  status.textContent = "Loading…";
  try {
    const { response, payload, text, bytes, elapsed } = await getResponse(path);
    const server = response.headers.get("Server-Timing")?.match(/application;dur=([\d.]+)/);
    const rows = [
      ["Request", "GET " + path],
      ["HTTP status", String(response.status)],
      ["Browser time", formatMs(elapsed)],
      ["Server time", formatMs(server ? Number(server[1]) : undefined)],
      ["Response body", bytes + " bytes"],
    ];
    metrics.replaceChildren(...rows.flatMap(([label, value]) => [element("dt", label), element("dd", value)]));
    metrics.hidden = false;
    responsePanel.hidden = false;
    responsePanel.open = path.startsWith(traceRoute) ? !response.ok : true;
    raw.textContent = payload === undefined ? text : JSON.stringify(payload, null, 2);
    status.textContent = response.ok ? "Request completed." : "Request returned an error.";
    if (response.ok && path.startsWith(traceRoute)) renderTrace(payload.stages);
  } catch (error) {
    status.textContent = "Could not load the request. " + error.message;
  } finally {
    send.disabled = false;
  }
}

function renderPipelineChart(chart) {
  const figure = element("figure");
  const image = element("img");
  image.src = "/diagnostics/charts/" + encodeURIComponent(chart.filename);
  image.alt = chart.title;
  image.loading = "lazy";
  const caption = element("figcaption");
  caption.append(element("p", chart.inference));
  if (chart.method) caption.append(element("p", chart.method, "muted"));
  figure.append(element("h4", chart.title), image, caption);
  return figure;
}

async function refreshPipeline() {
  const button = byId("refresh-pipeline");
  const status = byId("pipeline-status");
  const container = byId("pipeline-stages");
  button.disabled = true;
  status.textContent = "Loading…";
  try {
    const { response, payload } = await getResponse("/diagnostics/pipeline");
    container.replaceChildren();
    if (!response.ok) {
      status.textContent = payload?.error || "Could not load the offline pipeline report.";
      return;
    }

    status.textContent = [payload.source.catalog, payload.source.playlists, payload.generated_at]
      .filter(Boolean).join(" · ");
    const times = payload.stages.filter((stage) => typeof stage.elapsed_ms === "number")
      .map((stage) => [stage.title, stage.elapsed_ms]);
    if (times.length) container.append(barTable("Offline stage timings", times, "Milliseconds"));
    for (const stage of payload.stages) {
      const panel = renderStage(stage.title, stage);
      for (const chart of stage.charts) panel.append(renderPipelineChart(chart));
      container.append(panel);
    }
  } catch (error) {
    container.replaceChildren();
    status.textContent = "Could not load the offline pipeline report. " + error.message;
  } finally {
    button.disabled = false;
  }
}

endpoint.addEventListener("change", setRequestFields);
byId("request-form").addEventListener("submit", runRequest);
byId("refresh-pipeline").addEventListener("click", refreshPipeline);
setRequestFields();
refreshPipeline();
