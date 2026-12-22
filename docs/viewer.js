"use strict";

const scenes = [
  { id: "alpine", name: "Alpine village", dataset: "YouHQ40", clip: "001", videoBytes: 3043626, edgeBytes: 896683,
    detail: "Compare the rooflines and the window frames on the hillside." },
  { id: "football", name: "Football", dataset: "MetaSPS", clip: "nfl_Xl2agRgaRn4_clip7982", videoBytes: 82818, edgeBytes: 75341,
    detail: "Watch the jersey numbers and helmet bars as the players move." },
  { id: "tiger", name: "Tiger", dataset: "YouHQ40", clip: "002", videoBytes: 3155328, edgeBytes: 787856,
    detail: "Follow the whiskers and the stripes around the eyes." },
  { id: "tennis", name: "Tennis", dataset: "MetaSPS", clip: "tennis_JWOc8IU0xMM_clip7280", videoBytes: 63794, edgeBytes: 90723,
    detail: "Look at the net, the racket rim and the lettering behind the player." },
  { id: "square", name: "Town square", dataset: "YouHQ40", clip: "004", videoBytes: 3688658, edgeBytes: 637420,
    detail: "Inspect the clock, roof tiles and window mullions as the camera pans." }
];

const datasets = {
  YouHQ40: { width: 1920, height: 1080, frames: 33, patches: 50, url: "https://huggingface.co/datasets/Jacky1020/MetaVSR-YouHQ40" },
  MetaSPS: { width: 1280, height: 720, frames: 32, patches: 10, url: "https://huggingface.co/datasets/Jacky1020/MetaSPS" }
};
const fps = 8;
const mediaURL = file => "media/" + file;
const names = { lr: "LR input", sr: "MetaVSR 4×", hr: "HR reference" };
const $ = id => document.getElementById(id);
const video = $("stream");
const viewer = $("viewer");
const screenArea = $("screen");
const timeline = $("timeline");
const split = $("split");
const modes = document.querySelectorAll("[data-mode]");
const left = $("leftView").getContext("2d");
const right = $("rightView").getContext("2d");
const inputMini = $("inputMini").getContext("2d");
const edgeMini = $("edgeMini").getContext("2d");
const outputMini = $("outputMini").getContext("2d");
const tint = document.createElement("canvas").getContext("2d");
let scene;
let spec;
let views = ["lr", "sr"];
let showEdges = false;
let ready = false;
let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let speed = 1;
let scrubbing = false;
let callbackId;
let previousFrame = -1;

function renderLabel(label, view) {
  const factor = view === "lr" ? 4 : 1;
  const size = document.createElement("span");
  size.textContent = (spec.width / factor) + " × " + (spec.height / factor);
  label.replaceChildren(names[view], size);
}

function updateSplit() {
  const position = split.valueAsNumber;
  screenArea.style.setProperty("--split", position + "%");
  split.setAttribute("aria-valuetext", Math.round(position) + "% " + names[views[0]] + " on the left");
  const splitX = position * screenArea.clientWidth / 100;
  const gap = screenArea.clientWidth <= 600 ? 12 : 22;
  for (const [label, width, view] of [
    [$("leftLabel"), splitX, views[0]],
    [$("rightLabel"), screenArea.clientWidth - splitX, views[1]]
  ]) {
    const shortName = view === "sr" ? "MetaVSR" : view.toUpperCase();
    const name = width < 120 ? shortName : names[view];
    if (label.firstChild.data !== name) label.firstChild.data = name;
    label.style.visibility = width < label.offsetWidth + gap ? "hidden" : "visible";
  }
}

function updatePair() {
  renderLabel($("leftLabel"), views[0]);
  renderLabel($("rightLabel"), views[1]);
  split.setAttribute("aria-label", "Compare " + names[views[0]] + " with " + names[views[1]]);
  updateSplit();
  drawFrame();
}

function describeClip() {
  const link = document.createElement("a");
  link.href = spec.url;
  link.textContent = scene.dataset;
  link.title = scene.clip;
  $("caption").replaceChildren(link, " · " + (spec.width / 4) + " × " + (spec.height / 4)
    + " to " + spec.width + " × " + spec.height + " · " + spec.patches + "% of patches selected. " + scene.detail);
  const size = bytes => (bytes / 1000).toLocaleString("en-US", { maximumFractionDigits: 1 }) + " kB";
  $("lrSize").textContent = size(scene.videoBytes);
  $("edgeSize").textContent = size(scene.edgeBytes);
  $("outputSize").textContent = spec.width + " × " + spec.height;
  $("rateNote").textContent = "The H.264 video and JBIG2 edges total " + size(scene.videoBytes + scene.edgeBytes)
    + " for this clip."
    + (scene.dataset === "MetaSPS" ? " Video size is measured before adding noise and blur." : "");
}

// Each MP4 has one clock. SR and HR share the top row. The native LR frame
// and a half-scale visualization of its edge map sit directly below them.
function drawCrop(context, view) {
  const { width: w, height: h } = spec;
  const regions = {
    lr: [0, h, w / 4, h / 4],
    sr: [0, 0, w, h],
    hr: [w, 0, w, h],
    edge: [w / 4, h, w / 2, h / 2]
  };
  context.drawImage(video, ...regions[view], 0, 0, context.canvas.width, context.canvas.height);
}

function drawFrame() {
  if (!ready || video.readyState < 2) return;
  drawCrop(left, views[0]);
  drawCrop(right, views[1]);
  drawCrop(inputMini, "lr");
  drawCrop(edgeMini, "edge");
  drawCrop(outputMini, "sr");

  if (showEdges) {
    drawCrop(tint, "edge");
    tint.globalCompositeOperation = "multiply";
    tint.fillStyle = "#36faff";
    tint.fillRect(0, 0, tint.canvas.width, tint.canvas.height);
    tint.globalCompositeOperation = "source-over";
    for (const context of [left, right]) {
      context.fillStyle = "rgba(0, 10, 28, .38)";
      context.fillRect(0, 0, spec.width, spec.height);
      context.globalCompositeOperation = "screen";
      context.drawImage(tint.canvas, 0, 0, spec.width, spec.height);
      context.globalCompositeOperation = "source-over";
    }
  }
}

function displayTime(seconds) {
  return "0:" + String(Math.floor(seconds)).padStart(2, "0");
}

function showPosition(frame) {
  timeline.value = frame;
  timeline.style.setProperty("--progress", 100 * frame / (spec.frames - 1) + "%");
  timeline.setAttribute("aria-valuetext", "Frame " + (frame + 1) + " of " + spec.frames);
  $("time").textContent = displayTime(frame / fps) + " / " + displayTime(spec.frames / fps);
}

function paint(time) {
  const frame = Math.max(0, Math.min(spec.frames - 1, Math.floor(time * fps + .001)));
  if (frame !== previousFrame) {
    drawFrame();
    if (!scrubbing) showPosition(frame);
    previousFrame = frame;
  }
}

function stopUpdates() {
  if (callbackId === undefined) return;
  if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(callbackId);
  else cancelAnimationFrame(callbackId);
  callbackId = undefined;
}

function watchFrames() {
  stopUpdates();
  if (video.paused) return;
  const next = (_, metadata) => {
    callbackId = undefined;
    paint(metadata ? metadata.mediaTime : video.currentTime);
    watchFrames();
  };
  callbackId = video.requestVideoFrameCallback
    ? video.requestVideoFrameCallback(next)
    : requestAnimationFrame(next);
}

function setButton(button, label, icon) {
  button.setAttribute("aria-label", label);
  button.title = label;
  button.querySelector("use").setAttribute("href", "#" + icon);
}

function reflectPlayback() {
  if (video.paused) setButton($("playback"), "Play", "play");
  else setButton($("playback"), "Pause", "pause");
}

async function start() {
  if (!ready || !playing || scrubbing) return;
  try {
    await video.play();
  } catch (error) {
    if (error.name === "AbortError") return;
    playing = false;
    reflectPlayback();
  }
}

function chooseScene(nextScene) {
  stopUpdates();
  ready = false;
  scrubbing = false;
  previousFrame = -1;
  video.pause();
  scene = nextScene;
  spec = datasets[scene.dataset];
  $("error").hidden = true;
  $("poster").src = mediaURL((scene.id === "alpine" ? "preview" : scene.id) + ".jpg");
  $("poster").hidden = false;
  for (const button of $("scenes").children) {
    button.setAttribute("aria-pressed", String(button.dataset.id === scene.id));
  }
  for (const context of [left, right, tint]) {
    context.canvas.width = context === tint ? spec.width / 2 : spec.width;
    context.canvas.height = context === tint ? spec.height / 2 : spec.height;
  }
  for (const context of [inputMini, edgeMini, outputMini]) {
    context.clearRect(0, 0, context.canvas.width, context.canvas.height);
  }
  timeline.max = spec.frames - 1;
  showPosition(0);
  describeClip();
  updatePair();
  video.src = mediaURL(scene.id + ".mp4");
  video.load();
}

video.addEventListener("loadeddata", () => {
  if (video.videoWidth !== spec.width * 2 || video.videoHeight !== spec.height * 1.5) {
    $("error").hidden = false;
    return;
  }
  video.playbackRate = speed;
  ready = true;
  paint(video.currentTime);
  $("poster").hidden = true;
  start();
});
video.addEventListener("play", () => {
  reflectPlayback();
  watchFrames();
});
video.addEventListener("pause", () => {
  stopUpdates();
  reflectPlayback();
});
video.addEventListener("seeked", () => {
  previousFrame = -1;
  paint(video.currentTime);
});
video.addEventListener("error", () => {
  ready = false;
  $("error").hidden = false;
});
$("retry").addEventListener("click", () => chooseScene(scene));

for (const item of scenes) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "scene";
  button.dataset.id = item.id;
  const image = document.createElement("img");
  image.src = mediaURL(item.id + ".jpg");
  image.alt = "";
  button.append(image, item.name);
  button.addEventListener("click", () => {
    if (scene !== item) chooseScene(item);
    button.scrollIntoView({ block: "nearest", inline: "nearest" });
  });
  $("scenes").append(button);
}

for (const button of modes) {
  button.addEventListener("click", () => {
    for (const other of modes) other.setAttribute("aria-pressed", String(other === button));
    views = button.dataset.mode.split("-");
    updatePair();
  });
}
$("edges").addEventListener("click", () => {
  showEdges = !showEdges;
  $("edges").setAttribute("aria-checked", String(showEdges));
  drawFrame();
});
split.addEventListener("input", updateSplit);
split.addEventListener("keydown", event => {
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    split.value = split.valueAsNumber + (event.key === "ArrowLeft" ? -1 : 1) * (event.shiftKey ? 10 : 1);
    updateSplit();
  }
});
new ResizeObserver(updateSplit).observe(screenArea);

$("playback").addEventListener("click", () => {
  playing = video.paused;
  if (playing) start();
  else video.pause();
});
$("speed").addEventListener("click", () => {
  const rates = [1, .5, .25];
  speed = rates[(rates.indexOf(speed) + 1) % rates.length];
  video.playbackRate = speed;
  $("speed").textContent = speed + "×";
  $("speed").setAttribute("aria-label", "Playback speed, " + speed + "×");
});

timeline.addEventListener("pointerdown", event => {
  scrubbing = true;
  video.pause();
  timeline.setPointerCapture(event.pointerId);
});
timeline.addEventListener("input", () => {
  if (!ready) return;
  if (!scrubbing) {
    playing = false;
    video.pause();
  }
  const frame = timeline.valueAsNumber;
  showPosition(frame);
  video.currentTime = (frame + .1) / fps;
});
timeline.addEventListener("lostpointercapture", () => {
  scrubbing = false;
  start();
});

function reflectFullscreen() {
  const expanded = document.fullscreenElement === viewer || viewer.classList.contains("theater");
  setButton($("fullscreen"), expanded ? "Exit fullscreen" : "Enter fullscreen", expanded ? "collapse" : "expand");
}
$("fullscreen").addEventListener("click", async () => {
  if (document.fullscreenElement) {
    await document.exitFullscreen();
  } else if (viewer.classList.contains("theater")) {
    viewer.classList.remove("theater");
  } else {
    try {
      await viewer.requestFullscreen();
    } catch {
      viewer.classList.add("theater");
    }
  }
  reflectFullscreen();
});
document.addEventListener("fullscreenchange", reflectFullscreen);
document.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    viewer.classList.remove("theater");
    reflectFullscreen();
  }
});

let copyTimeout;
$("copyCitation").addEventListener("click", async () => {
  const code = $("bibtex");
  const button = $("copyCitation");
  let copied = false;
  try {
    await navigator.clipboard.writeText(code.textContent);
    copied = true;
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(code);
    copied = document.execCommand("copy");
    if (copied) selection.removeAllRanges();
  }
  button.querySelector("span").textContent = copied ? "Copied" : "Select and copy";
  button.querySelector("use").setAttribute("href", copied ? "#check" : "#copy");
  clearTimeout(copyTimeout);
  copyTimeout = setTimeout(() => {
    button.querySelector("span").textContent = "Copy BibTeX";
    button.querySelector("use").setAttribute("href", "#copy");
  }, 1800);
});

chooseScene(scenes[0]);
