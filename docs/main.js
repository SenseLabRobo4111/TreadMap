"use strict";

const clips = [...document.querySelectorAll("video:not(.film)")];
const still = matchMedia("(prefers-reduced-motion: reduce)");
const button = document.getElementById("pause");
const seen = new Set();     // clips on the screen
const stopped = new Set();  // clips that the reader has stopped
let paused = false;         // all clips stopped by the button

// Only clips on the screen run, and the lower ones load shortly before they come on it.
function update(clip) {
  if (still.matches) return;
  if (seen.has(clip) && !paused && !stopped.has(clip)) {
    if (clip.readyState < 3) clip.parentElement.classList.add("loading");
    clip.play().catch((error) => {
      // a phone that saves power refuses, then the reader can start the clip
      if (error.name === "NotAllowedError") clip.controls = true;
    });
  } else {
    clip.pause();
    clip.parentElement.classList.remove("loading");
  }
}

function setMotion() {
  button.hidden = still.matches;
  for (const clip of clips) {
    clip.autoplay = false;
    clip.controls = still.matches;
    if (still.matches) clip.pause();
    else update(clip);
  }
}

const watcher = new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    if (isIntersecting) seen.add(target);
    else seen.delete(target);
    update(target);
  }
}, { threshold: 0.15 });

const loader = new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    if (!isIntersecting) continue;
    if (!still.matches) target.preload = "auto";
    loader.unobserve(target);
  }
}, { rootMargin: "300px 0px" });

// When the first clip is there, the others load one after the other, so that they run when the reader gets to them
const waiting = clips.slice(1);
function loadNext() {
  const clip = waiting.shift();
  if (!clip || still.matches || navigator.connection?.saveData) return;
  let done = false;
  const next = () => { if (!done) { done = true; loadNext(); } };
  if (clip.readyState > 3 || !clip.offsetParent) return next();
  clip.addEventListener("canplaythrough", next, { once: true });
  setTimeout(next, 15000);
  clip.preload = "auto";
}
if (clips[0].readyState > 3) loadNext();
else clips[0].addEventListener("canplaythrough", loadNext, { once: true });

for (const clip of clips) {
  watcher.observe(clip);
  loader.observe(clip);
  clip.addEventListener("playing", () => clip.parentElement.classList.remove("loading"));
  // a click stops one clip and starts it again
  clip.addEventListener("click", () => {
    if (clip.controls) return;
    if (clip.paused) {
      stopped.delete(clip);
      clip.play().catch(() => { clip.controls = true; });
    } else {
      stopped.add(clip);
      clip.pause();
    }
  });
}

button.addEventListener("click", () => {
  paused = !paused;
  stopped.clear();
  button.textContent = paused ? "Play all clips" : "Pause all clips";
  clips.forEach(update);
});

still.addEventListener("change", setMotion);
setMotion();

// ---------------------------------------------------------------------------
// The table: flat ground, the best of two groups by the mean error of the visible ground, and three fixed methods

function fillTable({ data_sets, rows }) {
  const mean = data_sets.indexOf("Mean");
  const named = (name) => rows.find((row) => row.method === name);
  const best = (group) => rows
    .filter((row) => row.group.startsWith(group) && row.seen[mean] !== null)
    .sort((a, b) => a.seen[mean] - b.seen[mean])[0];
  const chosen = [
    [named("Flat ground"), "no network"],
    [best("Single images"), "best on single images"],
    [best("Streaming"), "best streaming baseline"],
    [named("MapAnything"), "with odometry"],
    [named("Pi3X"), "with odometry"],
    [rows.find((row) => row.ours), ""],
  ];
  const cell = (tag, text) => Object.assign(document.createElement(tag), { textContent: text });
  const lines = chosen.map(([row, kind]) => {
    const line = document.createElement("tr");
    const name = cell("th", row.method + " ");
    name.scope = "row";
    if (kind) name.append(cell("span", kind));
    line.append(name);
    for (const ground of [row.seen, row.carries]) {
      line.append(cell("td", ground[mean] === null ? "running" : ground[mean].toFixed(1)));
    }
    if (row.ours) line.className = "ours";
    return line;
  });
  document.getElementById("rows").replaceChildren(...lines);
}

// without the file, the numbers in the page stay
fetch("assets/results.json").then((answer) => answer.json()).then(fillTable).catch(console.error);

// ---------------------------------------------------------------------------

const copy = document.getElementById("copy");
copy.addEventListener("click", async () => {
  const bib = document.getElementById("bib");
  try {
    await navigator.clipboard.writeText(bib.textContent);
    copy.textContent = "Copied";
  } catch {
    getSelection().selectAllChildren(bib);
    copy.textContent = "Selected";
  }
  setTimeout(() => { copy.textContent = "Copy"; }, 1800);
});
