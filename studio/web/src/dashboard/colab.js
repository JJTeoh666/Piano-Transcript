// Colab commands (moved from piano_ml/web_static/colab.js).
import { dashFetch } from './api.js';
export function mount(options = {}) {
  const cleanups = [];
  let alive = true;
const search = document.querySelector("#version-lookup");
const versionOptions = document.querySelector("#version-options");
const message = document.querySelector("#colab-message");
const recipePanel = document.querySelector("#colab-recipe");
const title = document.querySelector("#recipe-title");
const recipeNote = document.querySelector("#recipe-note");
const cellOptions = document.querySelector("#cell-options");
const cellNote = document.querySelector("#cell-note");
const code = document.querySelector("#colab-code");
const copyStatus = document.querySelector("#copy-status");
const archive = document.querySelector("#colab-archive");
const setup = document.querySelector("#colab-setup");
const setupCells = document.querySelector("#setup-cells");

let versions = [];

function normalizedVersion(value) {
  return value.trim().replace(/^v\s*/i, "").toLowerCase();
}

function setNote(element, text) {
  element.textContent = text;
  element.hidden = !text;
}

function fillCell(field, text) {
  field.value = text;
  const lines = text.split("\n").length;
  field.rows = Math.min(18, Math.max(4, lines + 1, Math.ceil(text.length / 100)));
  field.scrollTop = 0;
}

async function copyCell(field, status) {
  const text = field.value;
  try {
    await navigator.clipboard.writeText(text);
    if (field.value === text) status.textContent = "Copied. Paste into a Colab code cell.";
  } catch {
    if (field.value !== text) return;
    field.focus();
    field.select();
    status.textContent = "Cell selected. Use your copy shortcut.";
  }
}

function showCell(cell, index) {
  for (const [position, button] of Array.from(cellOptions.children).entries()) {
    button.setAttribute("aria-pressed", String(position === index));
  }
  setNote(cellNote, cell.note);
  fillCell(code, cell.code);
  code.setAttribute("aria-label", `${cell.label} Colab cell`);
  copyStatus.textContent = "";
}

function showRecipe(recipe) {
  recipePanel.hidden = !recipe;
  message.hidden = Boolean(recipe);
  const hasOwnSetup = recipe?.cells[0]?.label.startsWith("Set up ");
  archive.hidden = Boolean(hasOwnSetup) || !archive.hasAttribute("href");
  setup.hidden = Boolean(hasOwnSetup) || !setupCells.childElementCount;
  for (const button of versionOptions.children) {
    button.setAttribute("aria-current", String(button.dataset.version === recipe?.version));
  }
  if (!recipe) {
    code.value = "";
    return;
  }

  title.textContent = recipe.title;
  setNote(recipeNote, recipe.adapted
    ? "Adapted from the local training recipe with CUDA and checkpoint paths on Drive."
    : recipe.note);
  cellOptions.replaceChildren();
  for (const [index, cell] of recipe.cells.entries()) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = cell.label;
    button.addEventListener("click", () => showCell(cell, index));
    cellOptions.append(button);
  }
  const startIndex = recipe.cells.findIndex(cell => cell.label === "Start a fresh 100-epoch run");
  const initialIndex = startIndex < 0 ? 0 : startIndex;
  showCell(recipe.cells[initialIndex], initialIndex);

  try {
    localStorage.setItem("piano-colab-version", recipe.version);
  } catch {
    // storage is a convenience
  }
}

function lookupVersion() {
  const query = normalizedVersion(search.value);
  const matches = versions.filter(recipe => normalizedVersion(recipe.version).startsWith(query));
  versionOptions.replaceChildren();
  for (const recipe of matches) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = recipe.version;
    button.dataset.version = recipe.version;
    button.addEventListener("click", () => showRecipe(recipe));
    versionOptions.append(button);
  }

  const exact = matches.find(recipe => normalizedVersion(recipe.version) === query);
  const recipe = exact ?? (!query || matches.length === 1 ? matches[0] : null);
  showRecipe(recipe);
  if (!recipe) {
    message.textContent = matches.length
      ? "Choose a matching version."
      : `No Colab commands found for “${search.value.trim()}”.`;
  }
}

function showSetup(cells) {
  for (const [index, cell] of cells.entries()) {
    const section = document.createElement("section");
    section.className = "setup-cell";
    const heading = document.createElement("div");
    heading.className = "setup-heading";
    const field = document.createElement("textarea");
    field.id = `setup-code-${index + 1}`;
    field.className = "colab-code";
    field.readOnly = true;
    field.spellcheck = false;
    fillCell(field, cell.code);
    const label = document.createElement("label");
    label.htmlFor = field.id;
    label.textContent = `${index + 1}. ${cell.label}`;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-cell";
    button.textContent = "Copy cell";
    button.setAttribute("aria-label", `Copy cell for ${cell.label.toLowerCase()}`);
    const note = document.createElement("p");
    note.className = "colab-note";
    setNote(note, cell.note);
    const status = document.createElement("p");
    status.className = "copy-status";
    status.setAttribute("role", "status");
    button.addEventListener("click", () => copyCell(field, status));
    heading.append(label, button);
    section.append(heading, note, field, status);
    setupCells.append(section);
  }
}

async function loadCatalog() {
  const response = await dashFetch("colab-commands");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const catalog = await response.json();
  if (!catalog.versions.length) {
    message.textContent = "No Colab commands were found in the project README.";
    return;
  }
  versions = catalog.versions;
  if (catalog.archive_url) archive.href = catalog.archive_url;
  showSetup(catalog.setup);
  let remembered = "";
  try {
    remembered = localStorage.getItem("piano-colab-version") ?? "";
  } catch {
    remembered = "";
  }
  search.value = remembered;
  search.disabled = false;
  lookupVersion();
}

search.addEventListener("input", lookupVersion);
document.querySelector("#copy-cell").addEventListener("click", () => copyCell(code, copyStatus));
loadCatalog().catch(() => {
  if (alive) message.textContent = "Could not load commands from the project README. Reload to try again.";
});
  return () => {
    alive = false;
    for (const cleanup of cleanups) cleanup();
  };
}
