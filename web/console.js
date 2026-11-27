"use strict";

const byId = (id) => document.getElementById(id);
const endpoint = byId("endpoint");
const form = byId("request-form");
const send = byId("send");
const status = byId("status");
const results = byId("results");
const raw = byId("raw");
const rawPanel = byId("raw-panel");
const fields = {
  search: byId("search-fields"),
  recommend: byId("recommend-fields"),
  health: byId("health-fields"),
};
let currentRequest;

function requestPath() {
  const params = new URLSearchParams();
  if (endpoint.value === "search") {
    params.set("q", byId("query").value.trim());
  }
  if (endpoint.value === "recommend") {
    params.set("track_id", byId("track-id").value.trim());
    params.set("k", byId("count").value);
    params.set("clean_only", String(byId("clean-only").checked));
  }
  return "/" + endpoint.value + (params.size ? "?" + params : "");
}

function preview() {
  byId("request-path").textContent = "GET " + requestPath();
}

function selectEndpoint() {
  currentRequest?.abort();
  currentRequest = undefined;
  send.disabled = false;
  for (const [name, group] of Object.entries(fields)) {
    group.hidden = name !== endpoint.value;
    for (const input of group.querySelectorAll("input")) input.disabled = group.hidden;
  }
  status.textContent = "";
  status.dataset.error = "false";
  rawPanel.hidden = true;
  rawPanel.open = false;
  results.replaceChildren(element("p", "Send a request to see the response.", "empty"));
  preview();
}

function element(tag, message, className) {
  const node = document.createElement(tag);
  node.textContent = message;
  if (className) node.className = className;
  return node;
}

function trackRow(row, route) {
  const article = document.createElement("article");
  article.className = "track";
  const info = document.createElement("div");
  info.append(element("h3", row.track_name),
    element("p", row.artists + " · " + row.track_genre.replaceAll("|", " / "), "meta"));
  article.append(info);
  if (route === "search") {
    const button = element("button", "Use track", "use-track");
    button.type = "button";
    button.setAttribute("aria-label", "Use " + row.track_name + " for recommendations");
    button.addEventListener("click", () => {
      byId("track-id").value = row.track_id;
      endpoint.value = "recommend";
      selectEndpoint();
      byId("track-id").focus();
    });
    article.append(button);
  } else {
    info.append(element("p",
      "Distance " + row.audio_distance.toFixed(3) +
      " · Predicted popularity " + row.predicted_popularity.toFixed(1) +
      " · Probability ≥60: " + (row.probability_popularity_ge_60 * 100).toFixed(1) + "%" +
      (row.explicit ? " · Explicit" : ""), "meta"));
  }
  return article;
}

function showResponse(route, response, payload, elapsed) {
  status.textContent = "HTTP " + response.status + " · " + elapsed + " ms";
  status.dataset.error = String(!response.ok);
  raw.textContent = JSON.stringify(payload, null, 2);
  rawPanel.hidden = false;
  if (!response.ok) {
    results.replaceChildren(element("p", payload.error || "Request failed.", "empty"));
  } else if (route === "health") {
    results.replaceChildren(element("p",
      "Service " + payload.status + " · " + payload.tracks.toLocaleString() + " tracks", "empty"));
  } else if (payload.length === 0) {
    results.replaceChildren(element("p", "No matching tracks.", "empty"));
  } else {
    results.replaceChildren(...payload.map((row) => trackRow(row, route)));
  }
}

endpoint.addEventListener("change", selectEndpoint);
form.addEventListener("input", preview);
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const route = endpoint.value;
  const path = requestPath();
  const controller = new AbortController();
  currentRequest = controller;
  send.disabled = true;
  status.textContent = "Sending…";
  status.dataset.error = "false";
  rawPanel.hidden = true;
  results.replaceChildren();
  const start = performance.now();
  try {
    const response = await fetch(path, {signal: controller.signal});
    const payload = await response.json();
    if (currentRequest === controller) {
      showResponse(route, response, payload, Math.round(performance.now() - start));
    }
  } catch (error) {
    if (currentRequest === controller) {
      status.textContent = "Request failed";
      status.dataset.error = "true";
      results.replaceChildren(element("p", "Check that the Python server is running and try again.", "empty"));
    }
  } finally {
    if (currentRequest === controller) {
      currentRequest = undefined;
      send.disabled = false;
    }
  }
});

selectEndpoint();
