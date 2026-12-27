// Quest side of the hand teleop: a thin WebXR sensor.
// The page reads the hand joints and the headset pose and sends them to the Pi, which turns them into
// landmarks and runs the dead-man switch (wire format: xr.py). It is served by run_server.py over
// HTTPS, because WebXR needs a secure page. There is no third-party code and nothing is drawn in XR:
// the AR mode shows the passthrough, and a short tone tells whether the robot is following.

const SEND_MAX_HZ = 30; // frames per second sent to the Pi
const JOINTS = 25; // hand joints of the WebXR Hand Input spec
const FEATURES = ["hand-tracking", "local-floor"];
const MODES = {
  "immersive-ar": { label: "AR（パススルー）", clear: [0, 0, 0, 0], button: "btn-ar" },
  "immersive-vr": { label: "VR", clear: [0.05, 0.06, 0.08, 1], button: "btn-vr" },
};
const STATE_TEXT = {
  disarmed: ["無効（Pi のコンソールで Enter）", "warn"],
  no_producer: ["送信なし", "warn"],
  stale: ["途切れ（保持）", "warn"],
  no_hand: ["手が見えない（保持）", "warn"],
  idle: ["待機（もう一方の手を握ると追従）", "ok"],
  engaged: ["追従中", "ok"],
};

const $ = (id) => document.getElementById(id);
const banner = $("banner");
const round = (value) => Math.round(value * 1e6) / 1e6;
const point = (p) => [round(p.x), round(p.y), round(p.z)];

const state = {
  ws: null,
  connected: false,
  supported: {}, // session modes the headset reports, filled by checkSupport()
  session: null,
  space: null,
  layer: null,
  gl: null,
  mode: null,
  lastSendMs: 0,
  sent: 0,
  lastState: null,
};

// ------------------------------------------------------------------ page <-> Pi

function wsUrl() {
  const override = new URLSearchParams(location.search).get("ws"); // e.g. ?ws=wss://<pi-ip>:8790/ws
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
    release();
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

function release() {
  // let go: the robot holds where it is
  send({ type: "control", engage: false });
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
  banner.textContent = text;
}

function refreshControls() {
  setChip("ws", state.connected ? "サーバ: 接続中" : "サーバ: 切断（再接続中）", state.connected ? "ok" : "bad");
  const running = state.session !== null;
  setChip("session", running ? `セッション: ${MODES[state.mode].label}` : "セッション: なし", running ? "ok" : "");
  for (const mode of Object.keys(MODES)) {
    $(MODES[mode].button).disabled = running || !state.supported?.[mode];
  }
  if (!running) setChip("hands", "手: -", "");
}

function renderServer(msg) {
  const [text, level] = STATE_TEXT[msg.state] ?? [msg.state ?? "-", ""];
  setChip("state", `状態: ${text}`, level);
  $("info-lm").textContent = `${msg.lm_fps ?? 0} fps`;
  $("info-age").textContent = msg.age_ms == null ? "-" : `${msg.age_ms} ms`;
  $("info-control").textContent = msg.control ?? "-";
  $("info-sent").textContent = String(state.sent);
  if (msg.state === "engaged" && state.lastState !== "engaged") tone(true);
  else if (msg.state !== "engaged" && state.lastState === "engaged") tone(false);
  state.lastState = msg.state;
}

// ------------------------------------------------------------------ sound

let audio = null;

function unlockAudio() {
  // has to happen in a click
  const Context = window.AudioContext ?? window.webkitAudioContext;
  if (!Context) return;
  audio ??= new Context();
  audio.resume?.();
}

function tone(up) {
  if (!audio) return;
  const now = audio.currentTime;
  const osc = audio.createOscillator();
  const gain = audio.createGain();
  osc.type = "sine";
  osc.frequency.setValueAtTime(up ? 520 : 780, now);
  osc.frequency.exponentialRampToValueAtTime(up ? 780 : 520, now + 0.12);
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(0.2, now + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.2);
  osc.connect(gain).connect(audio.destination);
  osc.start(now);
  osc.stop(now + 0.22);
}

// ------------------------------------------------------------------ WebXR

async function checkSupport() {
  if (!navigator.xr) {
    setChip("xr", "WebXR: 非対応（Quest の Meta Quest Browser で開いてください）", "bad");
    return;
  }
  state.supported = {};
  for (const mode of Object.keys(MODES)) {
    state.supported[mode] = await navigator.xr.isSessionSupported(mode).catch(() => false);
  }
  const any = Object.values(state.supported).some(Boolean);
  setChip("xr", any ? "WebXR: 対応" : "WebXR: このヘッドセットでは使えません", any ? "ok" : "bad");
  refreshControls();
}

async function start(mode) {
  if (!navigator.xr || state.session) return;
  unlockAudio();
  let session;
  try {
    session = await navigator.xr.requestSession(mode, { requiredFeatures: FEATURES });
  } catch (error) {
    const hint = mode === "immersive-ar" ? "AR で手の追跡が使えないときは「VR で開始」を試してください。\n" : "";
    setBanner(
      "warn",
      `${MODES[mode].label} を開けませんでした: ${error.name}${error.message ? ` (${error.message})` : ""}\n` +
        `${hint}Quest の設定で手の追跡（Hand and body tracking）がオンか、コントローラーを置いたか確認してください。`
    );
    return;
  }
  try {
    const canvas = document.createElement("canvas");
    const options = { alpha: true, antialias: false, xrCompatible: true };
    const gl = canvas.getContext("webgl2", options) ?? canvas.getContext("webgl", options);
    if (!gl) throw new Error("WebGL が使えません");
    const layer = new XRWebGLLayer(session, gl, { alpha: true });
    await session.updateRenderState({ baseLayer: layer });
    const space = await session.requestReferenceSpace("local-floor");
    Object.assign(state, { session, space, layer, gl, mode, sent: 0, lastSendMs: 0 });
  } catch (error) {
    await session.end().catch(() => {});
    setBanner("bad", `セッションを準備できませんでした: ${error.name}${error.message ? ` (${error.message})` : ""}`);
    return;
  }
  setBanner("info", "両手をヘッドセットの前に出してください。もう一方の手を握っている間だけ追従します。");
  session.addEventListener("end", onSessionEnd);
  refreshControls();
  session.requestAnimationFrame(onFrame);
}

function onSessionEnd() {
  const sent = state.sent;
  Object.assign(state, { session: null, space: null, layer: null, gl: null, mode: null });
  release(); // nothing follows any more: say so now, not when the server's watchdog notices
  refreshControls();
  setBanner("info", `セッションを終了しました（${sent} フレームを送信）。`);
}

function onFrame(time, frame) {
  const { session, gl, layer } = state;
  if (!session) return;
  session.requestAnimationFrame(onFrame);
  gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
  gl.clearColor(...MODES[state.mode].clear); // AR: transparent, so the passthrough shows
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (time - state.lastSendMs >= 1000 / SEND_MAX_HZ) {
    state.lastSendMs = time;
    sendFrame(frame);
  }
}

function sendFrame(frame) {
  const hands = [];
  let seen = 0;
  for (const input of state.session.inputSources) {
    if (!input.hand || (input.handedness !== "left" && input.handedness !== "right")) continue;
    const joints = [];
    for (let i = 0; i < JOINTS; i++) {
      const pose = frame.getJointPose(input.hand[i], state.space);
      joints.push(pose ? point(pose.transform.position) : null);
    }
    if (joints[0]) seen += 1;
    hands.push({ h: input.handedness, j: joints });
  }
  setChip("hands", `手: ${seen} / 2`, seen === 2 ? "ok" : "warn");
  const view = frame.getViewerPose(state.space);
  if (!view) {
    release(); // headset not tracked: the Pi holds
    return;
  }
  const transform = view.transform;
  send({
    type: "xr",
    t: Date.now(),
    src: "quest",
    mode: state.mode === "immersive-ar" ? "ar" : "vr",
    view: [...point(transform.position), ...point(transform.orientation)],
    hands,
  });
  state.sent += 1;
}

// ------------------------------------------------------------------ controls

function bindControls() {
  $("btn-ar").addEventListener("click", () => start("immersive-ar"));
  $("btn-vr").addEventListener("click", () => start("immersive-vr"));
  $("stop").addEventListener("click", estop);
  addEventListener("keydown", (event) => {
    if (event.code === "Escape" || event.code === "KeyS") estop();
  });
  addEventListener("blur", release);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) release();
  });
  addEventListener("pagehide", release);
  addEventListener("beforeunload", release);
}

bindControls();
connect();
checkSupport();
