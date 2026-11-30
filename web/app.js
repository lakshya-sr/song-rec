"use strict";

const byId = (id) => document.getElementById(id);
const query = byId("query");
const clearSearch = byId("clear-search");
const count = byId("count");
const cleanOnly = byId("clean-only");
const genre = byId("genre");
const language = byId("language");
const languageNames = new Intl.DisplayNames(undefined, { type: "language" });
const discoverNav = byId("discover-nav");
const savedNav = byId("saved-nav");
const panels = {
  featured: byId("featured-section"),
  search: byId("search-section"),
  recommend: byId("recommend-section"),
  saved: byId("saved-section"),
};
const storageKey = "aftertone.saved";
const savedTracks = new Map(readSavedTracks().map((track) => [track.track_id, track]));
const artwork = new Map();

let seed;
let searchTimer;
let request;
let currentPanel = "featured";

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function icon(name, className = "") {
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("class", ("icon " + className).trim());
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(svgNS, "use");
  use.setAttribute("href", "#icon-" + name);
  svg.append(use);
  return svg;
}

function announce(message) {
  byId("announcements").textContent = message;
}

function displayMessage(element, message) {
  element.textContent = message;
  element.hidden = !message;
}

function showPanel(name) {
  currentPanel = name;
  for (const [key, panel] of Object.entries(panels)) {
    panel.hidden = key !== name;
  }

  byId("hero").hidden = name === "recommend" || name === "saved";
  for (const [nav, active] of [[discoverNav, name !== "saved"], [savedNav, name === "saved"]]) {
    nav.classList.toggle("is-current", active);
    if (active) nav.setAttribute("aria-current", "page");
    else nav.removeAttribute("aria-current");
  }
}

function focusPanel(name) {
  byId(name + "-title").focus({ preventScroll: true });
  panels[name].scrollIntoView({ block: "start" });
}

function stopRequest() {
  clearTimeout(searchTimer);
  request?.abort();
  request = undefined;
}

async function getJson(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error("Request failed");
  return response.json();
}

function formatArtists(track) {
  return track.artists.split(";").join(", ");
}

function trackDetails(track, showGenre) {
  const tags = showGenre && track.track_genre.split("|").join(" / ");
  return [formatArtists(track), tags, track.language && languageNames.of(track.language)]
    .filter(Boolean).join(" · ");
}

function cover(track) {
  const featuredCover = artwork.get(track.track_id);
  const art = node("span", "track-art");
  art.setAttribute("aria-hidden", "true");
  if (featuredCover === undefined) {
    const hash = Array.from(track.track_id).reduce((sum, character) => sum + character.codePointAt(0), 0);
    art.dataset.cover = String(hash % 4);
    art.append(icon("note"));
  } else {
    art.dataset.cover = String(featuredCover);
    art.classList.add("has-art");
  }
  return art;
}

function trackCopy(track, showGenre = false) {
  const copy = node("span", "track-copy");
  const title = node("span", "track-title", track.track_name);
  if (track.explicit) {
    const explicit = node("span", "explicit-label", "E");
    explicit.setAttribute("aria-label", "Explicit");
    explicit.title = "Explicit";
    title.append(explicit);
  }
  copy.append(title, node("span", "track-subtitle", trackDetails(track, showGenre)));
  return copy;
}

function trackButton(track, className) {
  const button = node("button", className);
  button.type = "button";
  button.setAttribute("aria-label", "Find songs similar to " + track.track_name + " by " + formatArtists(track));
  button.addEventListener("click", () => selectSeed(track));
  return button;
}

function featuredCard(track) {
  const item = node("li");
  const button = trackButton(track, "featured-card");
  const arrow = node("span", "card-arrow");
  arrow.append(icon("up-right"));
  button.append(cover(track), trackCopy(track), arrow);
  item.append(button);
  return item;
}

function trackRow(track) {
  const item = node("li", "track-row");
  const button = trackButton(track, "track-action");
  button.append(cover(track), trackCopy(track, true), icon("right", "discovery-arrow"));

  const save = node("button", "icon-button");
  save.type = "button";
  save.setAttribute("aria-label", "Save " + track.track_name);
  updateBookmark(save, track);
  save.append(icon("bookmark"));
  save.addEventListener("click", () => toggleSaved(track, save));
  item.append(button, save);

  if (/^[a-z0-9]{22}$/i.test(track.track_id)) {
    const spotify = node("a", "icon-button");
    spotify.href = "https://open.spotify.com/track/" + track.track_id;
    spotify.target = "_blank";
    spotify.rel = "noopener noreferrer";
    spotify.title = "Open on Spotify";
    spotify.setAttribute("aria-label", "Open " + track.track_name + " on Spotify (new tab)");
    spotify.append(icon("up-right"));
    item.append(spotify);
  }
  return item;
}

async function loadTracks(path, list, message, loadingText, emptyText) {
  stopRequest();
  const controller = new AbortController();
  request = controller;
  list.replaceChildren();
  displayMessage(message, loadingText);
  announce(loadingText);

  try {
    const tracks = await getJson(path, controller.signal);
    if (request !== controller) return null;
    list.replaceChildren(...tracks.map(trackRow));
    displayMessage(message, tracks.length ? "" : emptyText);
    announce(tracks.length ? tracks.length + (tracks.length === 1 ? " track found." : " tracks found.") : emptyText);
    return tracks;
  } catch {
    if (request === controller) {
      const error = "Couldn’t load tracks. Check your connection and try again.";
      displayMessage(message, error);
      announce(error);
    }
    return null;
  } finally {
    if (request === controller) request = undefined;
  }
}

async function searchFor(term, focus = false) {
  if (!term) return;
  showPanel("search");
  const summary = byId("search-summary");
  summary.textContent = "Results for “" + term + "”";
  if (focus) focusPanel("search");

  const params = new URLSearchParams({ q: term });
  const tracks = await loadTracks(
    "/search?" + params,
    byId("search-tracks"),
    byId("search-message"),
    "Searching the catalog…",
    "No tracks found. Try a different title or artist.",
  );
  if (tracks?.length && currentPanel === "search") {
    summary.textContent = tracks.length === 1
      ? "1 match for “" + term + "”"
      : "Showing " + tracks.length + " matches for “" + term + "”";
  }
}

function returnToDiscovery(focus = false) {
  stopRequest();
  const term = query.value.trim();
  if (term) {
    searchFor(term, focus);
  } else {
    showPanel("featured");
    if (focus) {
      query.focus({ preventScroll: true });
      byId("hero").scrollIntoView({ block: "start" });
    }
  }
}

function selectSeed(track) {
  seed = track;
  showPanel("recommend");
  byId("seed-title").textContent = track.track_name;
  byId("seed-artist").textContent = trackDetails(track, true);
  byId("seed-art").replaceChildren(cover(track));
  byId("back").lastElementChild.textContent = query.value.trim() ? "Back to search" : "Back to discovery";
  focusPanel("recommend");
  loadRecommendations();
}

function loadRecommendations() {
  const params = new URLSearchParams({
    track_id: seed.track_id,
    k: count.value,
    clean_only: String(cleanOnly.checked),
    genre: genre.value,
    language: language.value,
  });
  loadTracks(
    "/recommend?" + params,
    byId("recommend-tracks"),
    byId("recommend-message"),
    "Finding similar tracks…",
    "No tracks match these filters. Try a broader genre, language, or explicit setting.",
  );
}

function readSavedTracks() {
  try {
    const tracks = JSON.parse(localStorage.getItem(storageKey) || "[]");
    if (Array.isArray(tracks)) {
      return tracks.filter((track) => track && typeof track.track_id === "string" &&
        typeof track.track_name === "string" && typeof track.artists === "string" &&
        typeof track.track_genre === "string");
    }
  } catch {
    return [];
  }
  return [];
}

function updateBookmark(button, track) {
  const saved = savedTracks.has(track.track_id);
  button.setAttribute("aria-pressed", String(saved));
  button.title = saved ? "Remove from saved" : "Save track";
}

function toggleSaved(track, button) {
  const wasSaved = savedTracks.has(track.track_id);
  if (wasSaved) savedTracks.delete(track.track_id);
  else savedTracks.set(track.track_id, track);

  let persisted = true;
  try {
    localStorage.setItem(storageKey, JSON.stringify([...savedTracks.values()]));
  } catch {
    persisted = false;
  }

  announce((wasSaved ? "Removed " : "Saved ") + track.track_name +
    (persisted ? "." : " for this session. Browser storage is unavailable."));
  if (currentPanel === "saved") {
    const neighbor = button.closest("li").nextElementSibling || button.closest("li").previousElementSibling;
    button.closest("li").remove();
    byId("saved-empty").hidden = savedTracks.size > 0;
    (neighbor?.querySelector("[aria-pressed]") || byId("saved-title")).focus();
  } else {
    updateBookmark(button, track);
  }
}

function showSaved() {
  stopRequest();
  showPanel("saved");
  byId("saved-tracks").replaceChildren(...[...savedTracks.values()].reverse().map(trackRow));
  byId("saved-empty").hidden = savedTracks.size > 0;
  focusPanel("saved");
}

async function loadFeatured() {
  const message = byId("featured-message");
  try {
    const tracks = await getJson("/featured");
    tracks.forEach((track, index) => artwork.set(track.track_id, index));
    byId("featured-tracks").replaceChildren(...tracks.map(featuredCard));
    if (!tracks.length) displayMessage(message, "Search the catalog to choose a starting track.");
  } catch {
    displayMessage(message, "Suggested tracks are unavailable. Try searching the catalog.");
  }
}

async function loadCatalogStatus() {
  try {
    const { tracks } = await getJson("/health");
    const status = byId("catalog-status");
    status.textContent = tracks.toLocaleString() + " tracks";
    status.hidden = false;
  } catch {
    // Search and recommendations show errors when a listener makes a request.
  }
}

async function loadCatalogFilters() {
  try {
    const filters = await getJson("/catalog-filters");
    for (const tag of filters.genres) {
      genre.add(new Option(tag.replaceAll("-", " "), tag));
    }
    for (const code of filters.languages) {
      language.add(new Option(languageNames.of(code), code));
    }
    byId("language-filter").hidden = !filters.languages.length;
    byId("language-note").hidden = Boolean(filters.languages.length);
  } catch {
    // The built-in genre modes are still available.
  }
}

query.addEventListener("input", (event) => {
  clearSearch.hidden = !query.value;
  if (event.isComposing) return;
  stopRequest();
  const term = query.value.trim();
  if (term) {
    searchTimer = setTimeout(() => searchFor(term), 280);
  } else {
    showPanel("featured");
  }
});
byId("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const term = query.value.trim();
  if (term) searchFor(term, true);
});
clearSearch.addEventListener("click", () => {
  query.value = "";
  clearSearch.hidden = true;
  returnToDiscovery();
  query.focus();
});
discoverNav.addEventListener("click", () => returnToDiscovery(true));
savedNav.addEventListener("click", showSaved);
byId("saved-discover").addEventListener("click", () => returnToDiscovery(true));
byId("back").addEventListener("click", () => returnToDiscovery(true));
count.addEventListener("change", loadRecommendations);
cleanOnly.addEventListener("change", loadRecommendations);
genre.addEventListener("change", loadRecommendations);
language.addEventListener("change", loadRecommendations);

loadFeatured();
loadCatalogStatus();
loadCatalogFilters();
