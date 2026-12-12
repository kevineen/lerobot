// Producer side of the hand teleop: MediaPipe runs in this page, only the landmarks go to the Pi.
// The page and the WebSocket are served by local_tools/hand_teleop/run_server.py (wire format: wire.py).

import { FilesetResolver, HandLandmarker, DrawingUtils } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35";

const TASKS_VERSION = "0.10.35";
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}/wasm`;
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const SEND_MAX_HZ = 30; // landmark frames per second sent to the Pi

// Same landmarks and formula as mapping.py; only used for the on-page finger bars.
const FINGERS = { index: "人差指", middle: "中指", ring: "薬指", thumb: "親指" };
const FINGER_TRIPLETS = { index: [0, 5, 8], middle: [0, 9, 12], ring: [0, 13, 16], thumb: [2, 3, 4] };
const ARM_JOINTS = { pan: "shoulder_pan", lift: "shoulder_lift", elbow: "elbow_flex", wflex: "wrist_flex", wroll: "wrist_roll" };
const STATE_TEXT = {
  disarmed: ["無効（Pi のコンソールで Enter）", "warn"],
  no_producer: ["映像なし", "warn"],
  stale: ["途切れ（保持）", "warn"],
  no_hand: ["手が見えない（保持）", "warn"],
  idle: ["待機（長押しで追従）", "ok"],
  engaged: ["追従中", "ok"],
};
const SOURCE_TEXT = {
  none: ["なし", "warn"],
  camera: ["カメラ", "ok"],
  file: ["動画ファイル", "ok"],
};

const $ = (id) => document.getElementById(id);
const video = $("video");
const overlay = $("overlay");
const ctx = overlay.getContext("2d");
const banner = $("banner");
const engageBtn = $("engage");
const round = (v) => Math.round(v * 1e6) / 1e6;

const state = {
  ws: null,
  connected: false,
  landmarker: null,
  source: "none", // "camera" | "file"
  held: false, // button or Space held
  toggle: false, // T pressed: stays engaged until T again, release or stop
  lastVideoTime: -1,
  lastSendMs: 0,
  sendStamps: [],
};

const isEngaged = () => state.held || state.toggle;

// ------------------------------------------------------------------ page <-> Pi

function wsUrl() {
  const override = new URLSearchParams(location.search).get("ws"); // e.g. ?ws=ws://<pi-ip>:8790/ws
  if (override) return override;
  return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
}

function connect() {
  let ws;
  try {
    ws = new WebSocket(wsUrl());
  } catch (error) {
    setChip("ws", `サーバ: URL を開けません (${error.message})`, "bad");
    return;
  }
  state.ws = ws;
  ws.onopen = () => {
    state.connected = true;
    refreshControls();
    sendControl();
  };
  ws.onmessage = (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }
    if (msg.type === "status") renderServer(msg);
  };
  ws.onclose = () => {
    state.connected = false;
    setChip("state", "状態: -", "");
    refreshControls();
    setTimeout(connect, 1000);
  };
}

function send(msg) {
  if (state.connected && state.ws.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify(msg));
}

function sendControl() {
  send({ type: "control", engage: isEngaged() });
}

function release() {
  // let go: the robot holds where it is, a new press starts from there
  state.held = false;
  state.toggle = false;
  refreshControls();
  sendControl();
}

function estop() {
  // stop and keep stopped until Enter at the Pi console
  release();
  send({ type: "estop" });
}

// ------------------------------------------------------------------ display

function setChip(name, text, level = "") {
  const chip = $(`chip-${name}`);
  chip.textContent = text;
  chip.dataset.level = level;
}

function setBanner(level, text) {
  banner.dataset.level = level;
  banner.dataset.kind = level; // lets the waiting notice be cleared without touching real errors
  banner.textContent = text;
}

function refreshControls() {
  setChip("ws", state.connected ? "サーバ: 接続中" : "サーバ: 切断（再接続中）", state.connected ? "ok" : "bad");
  const running = state.source !== "none";
  const ready = state.connected && state.landmarker !== null && running;
  engageBtn.disabled = !ready;
  engageBtn.textContent = ready ? (isEngaged() ? "追従中（離すと停止）" : "長押しで追従") : "準備中";
  engageBtn.classList.toggle("on", ready && isEngaged());
  const [text, level] = SOURCE_TEXT[state.source];
  setChip("source", `映像: ${text}`, level);
  if (running && !state.landmarker) {
    setBanner("warn", "MediaPipe のモデルを読み込んでいます…");
    banner.dataset.kind = "loading";
  } else if (banner.dataset.kind === "loading") setBanner("", "");
}

// ------------------------------------------------------------------ model

async function loadModel() {
  setChip("model", "モデル: 読み込み中", "warn");
  try {
    const vision = await FilesetResolver.forVisionTasks(WASM_URL);
    for (const delegate of ["GPU", "CPU"]) {
      try {
        state.landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate },
          runningMode: "VIDEO",
          numHands: 1,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
        setChip("model", `モデル: 準備完了 (${delegate})`, "ok");
        refreshControls();
        return;
      } catch (error) {
        console.warn(`${delegate} delegate failed`, error);
      }
    }
  } catch (error) {
    console.error(error);
  }
  setChip("model", "モデル: 失敗", "bad");
  showBanner("bad", "MediaPipe のモデルを読み込めませんでした。この端末のインターネット接続を確認して再読み込みしてください。");
}

function showBanner(level, text) {
  setBanner(level, text);
  banner.dataset.kind = "message";
}

// ------------------------------------------------------------------ video sources

function stopSource() {
  release();
  const stream = video.srcObject;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  state.source = "none";
  state.lastVideoTime = -1;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  $("speed").hidden = true;
  $("btn-play").hidden = true;
  refreshControls();
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    showBanner(
      "bad",
      "この開き方ではカメラを使えません（http:// で開いています）。\n" +
        "PC: ssh -N -L 8790:127.0.0.1:8790 <user>@<Pi の IP> を実行し、http://localhost:8790/ を開く\n" +
        "スマホ: Tailscale Serve の HTTPS アドレスで開く\n" +
        "録画済みの動画なら「動画ファイル」がそのまま使えます。"
    );
    return;
  }
  stopSource();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
  } catch (error) {
    showBanner("bad", `カメラを開けませんでした: ${error.name}（カメラの使用が許可されているか確認してください）`);
    return;
  }
  state.source = "camera";
  setMirror(true);
  showBanner("info", "カメラ: 手のひらをカメラに向けてください。");
  try {
    await navigator.wakeLock?.request("screen"); // keep a phone awake while tracking
  } catch {
    // not available or refused: tracking works without it
  }
  refreshControls();
}

async function startFile(file) {
  stopSource();
  video.src = URL.createObjectURL(file);
  video.loop = true;
  try {
    await video.play();
  } catch (error) {
    showBanner("bad", `動画を再生できませんでした: ${error.name}`);
    return;
  }
  state.source = "file";
  setMirror(false); // recordings are shown as they were shot
  $("speed").hidden = false;
  $("btn-play").hidden = false;
  $("btn-play").textContent = "一時停止";
  showBanner("info", `動画: ${file.name}（繰り返し再生。速度を落として確認できます）`);
  refreshControls();
}

function setMirror(on) {
  $("mirror").checked = on;
  $("video-wrap").classList.toggle("mirror", on);
}

// ------------------------------------------------------------------ per frame

function curlOf(lm, [a, b, c], aspect) {
  // x and z are fractions of the image width, y of its height: make them square before measuring
  const p = (i) => [lm[i].x * aspect, lm[i].y, lm[i].z * aspect];
  const v1 = p(a).map((value, i) => value - p(b)[i]);
  const v2 = p(c).map((value, i) => value - p(b)[i]);
  const n1 = Math.hypot(...v1);
  const n2 = Math.hypot(...v2);
  if (n1 < 1e-9 || n2 < 1e-9) return 0;
  const cos = Math.min(1, Math.max(-1, (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)));
  const bend = 180 - (Math.acos(cos) * 180) / Math.PI;
  return Math.min(1, Math.max(0, (bend - 20) / 140));
}

function process(now) {
  if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
  }
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const aspect = overlay.width / overlay.height;

  let results;
  try {
    results = state.landmarker.detectForVideo(video, now); // timestamps have to increase
  } catch (error) {
    console.error(error);
    return;
  }
  const landmarks = results.landmarks ?? [];
  const world = results.worldLandmarks ?? [];
  const handedness = results.handedness ?? results.handednesses ?? [];
  const drawing = new DrawingUtils(ctx);
  // With the selfie view on, "right on screen" is what the user sees, so x is sent mirrored.
  // The Python producer gets the same result by flipping the frame before detection.
  const mirror = $("video-wrap").classList.contains("mirror");
  const wirePoint = (p, worldSpace) => [round(mirror ? (worldSpace ? -p.x : 1 - p.x) : p.x), round(p.y), round(p.z)];
  const hands = [];
  for (let i = 0; i < landmarks.length; i++) {
    // the overlay is drawn in camera coordinates on a CSS-mirrored canvas, so it stays aligned
    drawing.drawConnectors(landmarks[i], HandLandmarker.HAND_CONNECTIONS, { color: "#00FF00", lineWidth: 3 });
    drawing.drawLandmarks(landmarks[i], { color: "#FF0000", radius: 3 });
    const category = handedness[i]?.[0];
    const hand = {
      h: category?.categoryName ?? category?.displayName ?? "Unknown",
      s: category?.score ?? 0,
      lm: landmarks[i].map((p) => wirePoint(p, false)),
    };
    if (world[i]?.length === 21) hand.w = world[i].map((p) => wirePoint(p, true));
    hands.push(hand);
  }
  renderLocal(landmarks[0], hands[0]?.h, now, aspect);
  send({
    type: "lm",
    t: Math.round(now),
    src: "browser",
    engage: isEngaged(),
    size: [video.videoWidth, video.videoHeight],
    hands,
  });
}

function renderLocal(lm, handLabel, now, aspect) {
  for (const [key, triplet] of Object.entries(FINGER_TRIPLETS)) {
    const value = lm ? curlOf(lm, triplet, aspect) : 0;
    $(`finger-${key}`).style.width = `${value * 100}%`;
    $(`finger-${key}-value`).textContent = value.toFixed(2);
  }
  state.sendStamps.push(now);
  state.sendStamps = state.sendStamps.filter((stamp) => now - stamp <= 1000);
  $("info-lm").textContent = `${state.sendStamps.length} fps`;
  $("info-hand").textContent = handLabel ? (handLabel === "Right" ? "右手" : handLabel === "Left" ? "左手" : handLabel) : "なし";
}

function renderServer(msg) {
  const [text, level] = STATE_TEXT[msg.state] ?? [msg.state ?? "-", ""];
  setChip("state", `状態: ${text}`, level);
  $("info-age").textContent = msg.age_ms == null ? "-" : `${msg.age_ms} ms`;
  $("info-control").textContent = msg.control ?? "-";
  for (const [name, joint] of Object.entries(ARM_JOINTS)) {
    const value = msg.arm_sent?.[joint] ?? 0;
    const fill = $(`arm-${name}-fill`);
    fill.style.left = value < 0 ? `${50 + value / 2}%` : "50%";
    fill.style.width = `${Math.abs(value) / 2}%`;
    $(`arm-${name}-value`).textContent = value.toFixed(1);
  }
  for (const key of Object.keys(FINGERS)) {
    $(`finger-${key}-sent`).textContent = msg.fingers_sent ? `送信 ${msg.fingers_sent[key].toFixed(2)}` : "";
  }
}

function tick() {
  if (state.landmarker && video.readyState >= 2 && video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;
    const now = performance.now();
    if (now - state.lastSendMs >= 1000 / SEND_MAX_HZ) {
      state.lastSendMs = now;
      process(now);
    }
  }
  requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ controls

function buildBars() {
  $("fingers").innerHTML = Object.keys(FINGERS)
    .map(
      (key) =>
        `<div class="bar"><span>${FINGERS[key]}</span><div class="track"><div class="fill" id="finger-${key}"></div></div>` +
        `<span><span id="finger-${key}-value">0.00</span> <small id="finger-${key}-sent"></small></span></div>`
    )
    .join("");
  $("arm").innerHTML = Object.keys(ARM_JOINTS)
    .map(
      (name) =>
        `<div class="bar"><span>${name}</span><div class="track center"><div class="fill" id="arm-${name}-fill"></div></div>` +
        `<span id="arm-${name}-value">0.0</span></div>`
    )
    .join("");
}

function bindControls() {
  $("btn-camera").addEventListener("click", startCamera);
  $("btn-file").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", (event) => {
    if (event.target.files[0]) startFile(event.target.files[0]);
    event.target.value = "";
  });
  $("speed").addEventListener("change", (event) => (video.playbackRate = Number(event.target.value)));
  $("btn-play").addEventListener("click", () => {
    $("btn-play").textContent = video.paused ? "一時停止" : "再生";
    if (video.paused) video.play();
    else video.pause();
  });
  $("mirror").addEventListener("change", (event) => $("video-wrap").classList.toggle("mirror", event.target.checked));
  $("stop").addEventListener("click", estop);

  // ENGAGE: hold the button (mouse, touch or pen) or Space. T toggles. Esc / S / 停止 = ESTOP.
  engageBtn.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    engageBtn.setPointerCapture(event.pointerId);
    state.held = true;
    refreshControls();
    sendControl();
  });
  engageBtn.addEventListener("pointerup", release);
  engageBtn.addEventListener("pointercancel", release);
  engageBtn.addEventListener("contextmenu", (event) => event.preventDefault());
  addEventListener("keydown", (event) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName)) return;
    if (event.code === "Space") {
      event.preventDefault();
      if (!event.repeat) {
        state.held = true;
        refreshControls();
        sendControl();
      }
    } else if (event.code === "KeyT") {
      state.toggle = !state.toggle;
      refreshControls();
      sendControl();
    } else if (event.code === "Escape" || event.code === "KeyS") {
      estop();
    }
  });
  addEventListener("keyup", (event) => {
    if (event.code === "Space") {
      event.preventDefault(); // no synthetic click on a focused button
      release();
    }
  });
  addEventListener("blur", () => {
    // the window lost focus (alt-tab, notification): nobody is holding the switch any more
    if (isEngaged()) release();
  });
  addEventListener("beforeunload", () => send({ type: "control", engage: false }));
}

buildBars();
bindControls();
connect();
loadModel();
requestAnimationFrame(tick);
