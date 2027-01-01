/* Browser side of the robot console (:8791).
 *
 * HTTP polling (500 ms) for state, batched POSTs (25 ms) for actions — the
 * proven Web Remote pattern; no WebSocket. Sliders are synced from the server
 * only while they are not focused, so a drag is never fought by the poller.
 */
"use strict";

const $ = (id) => document.getElementById(id);
const ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"];
const FINGERS = ["index", "middle", "ring", "thumb"];
const JOINT_LABELS = { shoulder_pan: "肩の回転", shoulder_lift: "肩の高さ", elbow_flex: "肘", wrist_flex: "手首の曲げ", wrist_roll: "手首の回転" };
// what a drag to the right (a larger number) does on the real arm — confirmed by the user 2026-12-30 for
// lift, elbow and flex; the two rotations were not asked
const JOINT_HINTS = {
  shoulder_pan: "右 = 数字が増える (回転方向は未確認)",
  shoulder_lift: "右 = 上腕が前に傾く (数字を減らしすぎると真上を越えて後ろへ倒れる)",
  elbow_flex: "右 = 前腕が上がる",
  wrist_flex: "右 = 指が下がる",
  wrist_roll: "右 = 手首が回る (手のひらの向きが変わる)",
};

let built = false;
let flushTimer = null;
let recordingJoint = null;
let lastTorque = null; // last polled server-side torque flag: the toggle uses this, not the button text
let lastState = null; // last polled state: the copy button reads the raw counts from it
const pending = { arm: {}, fingers: {} };

async function fetchJson(url, opts) {
  // a hung tunnel must not freeze the UI: give every request 2.5 s, then abort
  // (pollState's catch marks the connection error and the next poll retries)
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2500);
  try {
    const res = await fetch(url, { ...opts, signal: controller.signal });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  } finally {
    clearTimeout(timer);
  }
}

function post(url, body) {
  return fetchJson(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
}

function showToast(message) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => { el.hidden = true; }, 4000);
}

// -- action batching ---------------------------------------------------------

function queueAction(kind, name, value) {
  pending[kind][name] = value;
  if (flushTimer === null) {
    flushTimer = setTimeout(flushAction, 25);
  }
}

async function flushAction() {
  flushTimer = null;
  const body = {};
  if (Object.keys(pending.arm).length) body.arm = pending.arm;
  if (Object.keys(pending.fingers).length) body.fingers = pending.fingers;
  pending.arm = {};
  pending.fingers = {};
  if (!Object.keys(body).length) return;
  try {
    await post("/api/action", body);
  } catch (err) {
    showToast("action: " + err.message);
  }
}

// -- UI construction ---------------------------------------------------------

function jointRow(name) {
  const row = document.createElement("div");
  row.className = "jrow";
  row.dataset.joint = name;
  row.innerHTML = `
    <div class="jhead"><span class="jname">${name}<span class="jpname">(${JOINT_LABELS[name] || ""})</span></span><span class="jp" data-role="present">–</span></div>
    <div class="jhint">${JOINT_HINTS[name] || ""}</div>
    <div class="jslider">
      <input type="range" min="-100" max="100" step="0.5" value="0" data-role="target">
      <span class="jv" data-role="targetval">0.0</span>
    </div>
    <div class="jraw">
      <label>目標を raw で指定 <input type="number" step="1" data-role="rawtarget" placeholder="例 1546"></label>
      <span class="muted" data-role="rawrange"></span>
      <button data-role="rawgo" class="mini">この raw へ移動</button>
    </div>
    <div class="jlimits">
      <label>min <input type="number" step="0.5" data-role="limmin"></label>
      <button data-role="capmin" class="mini">現在をmin</button>
      <button data-role="capmax" class="mini">現在をmax</button>
      <label>max <input type="number" step="0.5" data-role="limmax"></label>
      <button data-role="recbtn" class="mini rec">範囲記録</button>
    </div>`;
  const slider = row.querySelector('[data-role="target"]');
  const targetval = row.querySelector('[data-role="targetval"]');
  slider.addEventListener("input", () => {
    const v = parseFloat(slider.value);
    targetval.textContent = normToRaw(v, row.range) + " (" + v.toFixed(1) + ")";
    queueAction("arm", name, v);
  });
  const rawInput = row.querySelector('[data-role="rawtarget"]');
  const goRaw = () => {
    const raw = parseInt(rawInput.value, 10);
    if (isNaN(raw)) {
      showToast(name + ": raw 値を整数で入力してください");
      return;
    }
    // the server converts raw counts with the calibration (the browser only knows it for display)
    post("/api/action", { arm_raw: { [name]: raw } }).catch((err) => showToast(name + ": " + err.message));
  };
  row.querySelector('[data-role="rawgo"]').addEventListener("click", goRaw);
  rawInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") goRaw();
  });
  row.querySelector('[data-role="capmin"]').addEventListener("click", () => captureLimit(name, "min"));
  row.querySelector('[data-role="capmax"]').addEventListener("click", () => captureLimit(name, "max"));
  row.querySelector('[data-role="recbtn"]').addEventListener("click", () => toggleRecord(name));
  for (const role of ["limmin", "limmax"]) {
    row.querySelector(`[data-role="${role}"]`).addEventListener("change", saveLimitsFromUi);
  }
  return row;
}

function fingerRow(name) {
  const row = document.createElement("div");
  row.className = "frow";
  row.dataset.finger = name;
  row.innerHTML = `
    <span class="jname">${name}</span>
    <input type="range" min="0" max="100" step="1" value="0" data-role="target">
    <span class="jv" data-role="targetval">0</span>`;
  const slider = row.querySelector('[data-role="target"]');
  slider.addEventListener("input", () => {
    row.querySelector('[data-role="targetval"]').textContent = slider.value;
    queueAction("fingers", name, parseFloat(slider.value) / 100);
  });
  return row;
}

function buildUi() {
  const joints = $("joints");
  joints.innerHTML = "";
  for (const name of ARM_JOINTS) joints.appendChild(jointRow(name));
  const fingers = $("fingers");
  fingers.innerHTML = "";
  for (const name of FINGERS) fingers.appendChild(fingerRow(name));
  $("torqueBtn").addEventListener("click", toggleTorque);
  $("homeBtn").addEventListener("click", () => homeAction("move"));
  $("homeSaveBtn").addEventListener("click", () => homeAction("save"));
  $("parkBtn").addEventListener("click", () => parkAction("move"));
  $("parkSaveBtn").addEventListener("click", () => parkAction("save"));
  $("estopBtn").addEventListener("click", () => estop());
  $("clearBtn").addEventListener("click", () => clearEstop());
  const speedSel = $("speedSel");
  for (const v of [0.25, 0.5, 1, 2, 4]) {
    const opt = document.createElement("option");
    opt.value = String(v);
    opt.textContent = String(v);
    speedSel.appendChild(opt);
  }
  speedSel.addEventListener("change", () => setSpeed(parseFloat(speedSel.value)));
  $("recordTip").addEventListener("click", () => recordMeasure("tip", "measureTip"));
  $("recordWrist").addEventListener("click", () => recordMeasure("wrist", "measureWrist"));
  $("copyRaw").addEventListener("click", copyRaw);
  $("rawLine").addEventListener("click", copyRaw);
  $("servoBtn").addEventListener("click", readServoSettings);
  $("pGainLiftBtn").addEventListener("click", () => setPGain({ shoulder_lift: 32 }));
  $("pGainElbowBtn").addEventListener("click", () => setPGain({ elbow_flex: 32 }));
  $("pGainResetBtn").addEventListener("click", () => setPGain(null));
  $("servoCopyBtn").addEventListener("click", async () => {
    const ok = await copyText($("servoOut").textContent);
    showToast(ok ? "サーボ設定をコピーしました" : "コピーできませんでした — 設定の行を選択してコピーしてください");
  });
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !event.repeat) estop();
  });
  built = true;
}

// -- rendering ---------------------------------------------------------------

function focusedIn(row) {
  return row.contains(document.activeElement) && document.activeElement.tagName === "INPUT";
}

function render(s) {
  lastState = s;
  lastTorque = !!s.torque;
  $("chipRobot").textContent = "robot: " + s.robot;
  setChip($("chipConn"), "接続", s.connected);
  setChip($("chipTorque"), "トルク", s.torque);
  $("chipEstop").hidden = !s.estop;
  // the control thread stopped ticking while the torque is on: nothing is sent and no guard runs
  const loopDead = !!s.torque && s.loop_dead_s !== null && s.loop_dead_s !== undefined;
  $("chipLoop").hidden = !loopDead;
  if (loopDead) $("chipLoop").textContent = "制御ループ停止 " + Number(s.loop_dead_s).toFixed(0) + " 秒 → すぐにトルク OFF (腕を支えて)";
  setChip($("chipCam"), "カメラ", s.camera);

  const errbar = $("errbar");
  const mismatchText = s.torque_mismatch
    ? "警告: サーボのトルクが実際には ON です（UI の状態と不一致）。ESTOP を押すか、サーボ電源を切ってください（腕を支えながら）"
    : "";
  const banner = s.error || mismatchText;
  errbar.hidden = !banner;
  errbar.textContent = banner || "";
  // the wrist roll rests across the raw 0/4095 wrap from its target: the servo cannot take the
  // short way, the console holds it — the long way round is an explicit choice
  const rollbar = $("rollbar");
  rollbar.hidden = !s.roll_wrap || !!s.roll_long_way;
  if (s.roll_wrap) {
    $("rollText").textContent = "wrist_roll: 目標 raw " + s.roll_wrap.want + " は折り返し点の向こう側 (現在 " + s.roll_wrap.here +
      "、遠回り 約 " + Math.round(Math.abs(s.roll_wrap.want - s.roll_wrap.here) / 4096 * 360) + "°)。";
    $("rollLongWayBtn").onclick = () => post("/api/roll", { long_way: true }).catch((err) => showToast(err.message));
  }

  const torqueBtn = $("torqueBtn");
  torqueBtn.textContent = s.torque ? "トルク OFF" : "トルク ON";
  torqueBtn.disabled = s.estop;
  $("homeBtn").disabled = !s.connected || !s.torque || !!s.estop; // gliding needs torque
  $("homeSaveBtn").disabled = !s.connected; // saving works with torque OFF (pose the arm by hand)
  $("parkBtn").disabled = !s.connected || !s.torque || !!s.estop; // gliding needs torque
  $("parkBtn").textContent = (s.stages_pending || []).length ? "折りたたみ位置へ (移動中)" : "折りたたみ位置へ";
  $("parkSaveBtn").disabled = !s.connected;
  $("clearBtn").hidden = !s.estop;

  const volts = s.voltages;
  $("volts").textContent = volts
    ? "サーボ電圧 [V]: " + ARM_JOINTS.map((n) => volts[n] ?? "–").join(" / ")
    : "サーボ電圧: –";

  const temps = s.temperatures;
  $("temps").textContent = temps
    ? "サーボ温度 [°C]: " + ARM_JOINTS.map((n) => (temps[n] ?? "–") + ((temps[n] ?? 0) > 60 ? "!" : "")).join(" / ")
    : "サーボ温度 [°C]: –";
  // the server used to send the pair as a JSON array ([arm, hand]); accept both
  // shapes so a page reload works against an older running server too
  const amps = s.currents;
  if (amps) {
    const armA = Array.isArray(amps) ? amps[0] : amps.arm;
    const handA = Array.isArray(amps) ? amps[1] : amps.hand;
    $("amps").textContent =
      "電流 [A]: 腕 " + ARM_JOINTS.map((n) => armA?.[n] ?? "–").join(" / ") +
      " ・ ハンド s1-8: " + [1, 2, 3, 4, 5, 6, 7, 8].map((i) => handA?.["s" + i] ?? "–").join(" / ");
  } else {
    $("amps").textContent = "電流 [A]: –";
  }

  const cam = $("cam");
  if (s.camera) {
    if (cam.hidden) cam.src = "/camera.mjpg";
    cam.hidden = false;
    $("camOff").hidden = true;
  } else {
    cam.removeAttribute("src");
    cam.hidden = true;
    $("camOff").hidden = false;
  }

  // goal speed: reference units per tick (12.5 raw counts each, whatever the calibrated range —
  // a floor box shrinks the range, not the motion) -> deg/s; lead caps are shown in counts too
  const speedSel = $("speedSel");
  if (document.activeElement !== speedSel && s.speed !== null && s.speed !== undefined) selectNumber(speedSel, s.speed);
  $("speedNote").textContent = (s.speed === null || s.speed === undefined ? "" : "肩で約 " + shoulderDegS(s) + "°/s") +
    " ・目標の先行上限 " + s.lead_cap + " (≈ " + Math.round(s.lead_cap * 12.5) + " counts)" +
    Object.keys(s.lead_by_joint || {}).map((n) => " (" + (JOINT_LABELS[n] || n) + " " + s.lead_by_joint[n] + " ≈ " + Math.round(s.lead_by_joint[n] * 12.5) + " counts)").join("") +
    (s.servo_p_gain === null || s.servo_p_gain === undefined
      ? ""
      : " ・P ゲイン " + (typeof s.servo_p_gain === "object"
          ? Object.entries(s.servo_p_gain).map(([n, v]) => (JOINT_LABELS[n] || n) + " " + v).join(" ")
          : "全関節 " + s.servo_p_gain)) +
    (s.servo_speed_cap === null || s.servo_speed_cap === undefined
      ? ""
      : " ・サーボ速度制限 " + (typeof s.servo_speed_cap === "object"
          ? "自動 (lift " + s.servo_speed_cap.shoulder_lift + " ≒ " + Math.round(s.servo_speed_cap.shoulder_lift * 1.32) + "°/s)"
          : s.servo_speed_cap));

  const fk = s.fk;
  $("fkNow").textContent = (fk
    ? "FK（現在姿勢）: 指先 " + fk.tip_cm.toFixed(1) + " cm ・ 手の付け根の板 " + fk.plate_cm.toFixed(1) +
      " cm ・ 手の取付部 " + fk.hand_mount_cm.toFixed(1) + " cm"
    : s.fk_error
      ? "FK: 使えません — " + s.fk_error
      : "FK: –（実機接続時に表示）") + floorText(s);
  $("rawLine").textContent = rawText(s);
  const measured = s.home_measured;
  $("measureOut").textContent = measured
    ? "記録: " + (measured.part === "tip" ? "指先" : "手の付け根の板") + " " + Number(measured.height_cm).toFixed(1) +
      " cm（" + measured.recorded + "）"
    : "記録された測定値: なし";
  const recent = s.ruler_recent || [];
  $("measureLog").textContent = recent.length
    ? "記録 (時刻 ・ 部位 ・ 実測 ・ FK ・ 差 ・ raw):\n" + recent.slice(-6).reverse().map((m) =>
        m.recorded.slice(11) + " ・ " + (m.part === "tip" ? "指先" : "付け根の板") + " ・ " + Number(m.height_cm).toFixed(1) +
        " cm ・ FK " + (m.fk_cm === null ? "–" : Number(m.fk_cm).toFixed(1)) + " ・ 差 " + (m.diff_cm === null ? "–" : Number(m.diff_cm).toFixed(1)) +
        (m.at_home ? " ・ ホーム" : "") + " ・ " + ARM_JOINTS.map((n) => m.raw_counts?.[n] ?? "?").join("/")).join("\n")
    : "";
  for (const id of ["recordTip", "recordWrist"]) $(id).disabled = !s.connected;

  recordingJoint = s.recording ? s.recording.joint : null;
  for (const name of ARM_JOINTS) {
    const row = document.querySelector(`.jrow[data-joint="${name}"]`);
    const j = s.joints[name] || {};
    row.querySelector('[data-role="present"]').textContent =
      fmt(j.present) + "  (raw " + (j.raw === null || j.raw === undefined ? "–" : j.raw) + ")" +
      (j.held ? " ・保持" : "");
    const slider = row.querySelector('[data-role="target"]');
    const targetval = row.querySelector('[data-role="targetval"]');
    const limits = j.limits || { min: -100, max: 100 };
    // raw <-> normalized of this joint: the calibration range is what maps to -100..100
    const cr = j.calibration_range;
    const rawLimits = Array.isArray(cr) ? { min: cr[0], max: cr[1] } : { min: 0, max: 4095 };
    if (!focusedIn(row)) {
      if (parseFloat(slider.min) !== limits.min) slider.min = limits.min;
      if (parseFloat(slider.max) !== limits.max) slider.max = limits.max;
      const target = j.target === null || j.target === undefined ? (j.present ?? 0) : j.target;
      slider.value = target;
      // while the ramp is still under way the goal actually being sent lags behind the target
      const goal = j.goal;
      const same = typeof goal === "number" && Math.abs(goal - target) <= 0.05;
      targetval.textContent = normToRaw(target, rawLimits) + " (" + Number(target).toFixed(1) + ")" +
        (same ? "" : " へ移動中 (今 " + normToRaw(goal, rawLimits) + ")");
      row.querySelector('[data-role="limmin"]').value = limits.min;
      row.querySelector('[data-role="limmax"]').value = limits.max;
    }
    row.range = rawLimits;
    if (!focusedIn(row)) {
      row.querySelector('[data-role="rawrange"]').textContent = "raw " + rawLimits.min + "–" + rawLimits.max;
    }
    const recBtn = row.querySelector('[data-role="recbtn"]');
    if (recordingJoint !== null) {
      if (recordingJoint === name) {
        recBtn.disabled = false;
        recBtn.textContent = "記録停止";
        recBtn.classList.add("active");
      } else {
        recBtn.disabled = true;
      }
    } else {
      recBtn.disabled = false;
      recBtn.textContent = "範囲記録";
      recBtn.classList.remove("active");
    }
  }

  for (const name of FINGERS) {
    const row = document.querySelector(`.frow[data-finger="${name}"]`);
    const target = (s.fingers[name] || {}).target ?? 0;
    const slider = row.querySelector('[data-role="target"]');
    if (!focusedIn(row)) {
      slider.value = Math.round(target * 100);
      row.querySelector('[data-role="targetval"]').textContent = Math.round(target * 100);
    }
  }
}

function normToRaw(norm, range) {
  // the bus maps normalized -100..100 linearly onto the calibration range [range.min, range.max]
  const { min, max } = range || { min: 0, max: 4095 };
  return Math.round(((norm + 100) / 200) * (max - min) + min);
}

function selectNumber(sel, value) {
  // pick the option equal to `value`, adding one for a speed the list does not have (e.g. 2.0 vs "2")
  let match = null;
  for (const opt of sel.options) {
    if (parseFloat(opt.value) === value) match = opt;
  }
  if (!match) {
    match = document.createElement("option");
    match.value = String(value);
    match.textContent = String(value);
    sel.appendChild(match);
  }
  sel.value = match.value;
}

function setChip(el, label, on) {
  el.textContent = label + (on ? " ON" : " OFF");
  el.classList.toggle("on", !!on);
  el.classList.toggle("off", label === "接続" && !on);
}

function fmt(value) {
  return value === null || value === undefined ? "–" : Number(value).toFixed(1);
}

// -- actions -----------------------------------------------------------------

async function toggleTorque() {
  const on = lastTorque === null ? $("torqueBtn").textContent.includes("ON") : !lastTorque;
  try {
    await post("/api/torque", { on });
  } catch (err) {
    showToast("トルク: " + err.message);
  }
}

async function parkAction(action) {
  // the folded pose to return to before torque OFF: shoulder first, then elbow + wrist, roll last
  try {
    const res = await post("/api/park", { action });
    if (action === "move") {
      showToast("折りたたみ位置へ移動します (肩 → 肘と手首 → 手首の回転)。届いたらトルク OFF");
    } else {
      const park = res.park || {};
      showToast("現在の位置を折りたたみ位置として保存しました: " + ARM_JOINTS.map((n) => `${n}=${park[n] ?? "–"}`).join(" / "));
    }
  } catch (err) {
    showToast("折りたたみ位置: " + err.message);
  }
}

async function homeAction(action) {
  try {
    const res = await post("/api/home", { action });
    if (action === "move") {
      showToast("ホーム姿勢へ移動します（ゆっくり滑走します）");
    } else {
      const home = res.home || {};
      showToast(
        "現在の位置をホームとして保存しました: " +
          ARM_JOINTS.map((n) => `${n}=${home[n] ?? "–"}`).join(" / ")
      );
    }
  } catch (err) {
    showToast("ホーム: " + err.message);
  }
}

function shoulderDegS(speedInfo) {
  const perUnit = (speedInfo.speed_deg_s && speedInfo.speed_deg_s.shoulder_lift) / speedInfo.speed;
  return Math.round(speedInfo.speed * (perUnit || 33));
}

async function setSpeed(value) {
  try {
    const res = await post("/api/speed", { speed: value });
    showToast("速度を " + res.speed + " にしました（肩で約 " + shoulderDegS(res) + "°/s）");
  } catch (err) {
    showToast("速度: " + err.message);
  }
}

// -- servo settings -----------------------------------------------------------

async function setPGain(gains) {
  // P of the position loop, live (RAM; back to what the servos had at torque OFF). 32 is the servo
  // default; with the fork's 16 the shoulder and elbow could not lift the hand (2026-12-30)
  try {
    const res = await post("/api/servo", { p_gain: gains });
    const now = res.servo_p_gain;
    showToast(gains === null ? "P ゲインを元に戻しました" : "P ゲイン: " + Object.entries(gains).map(([n, v]) => (JOINT_LABELS[n] || n) + " " + v).join(" ") + " (今: " + (now ? Object.entries(now).map(([n, v]) => (JOINT_LABELS[n] || n) + " " + v).join(" ") : "なし") + ")");
  } catch (err) {
    showToast("P ゲイン: " + err.message);
  }
}

async function readServoSettings() {
  // what the position loop runs with: the fork halves P (16, default 32) only while calibrating, and
  // that is RAM — after a power cycle the servos are back at their defaults without anyone noticing
  $("servoBtn").disabled = true;
  try {
    const res = await fetchJson("/api/servo");
    $("servoOut").textContent = servoText(res.servo || {});
  } catch (err) {
    $("servoOut").textContent = "サーボ設定: " + err.message;
  } finally {
    $("servoBtn").disabled = false;
  }
}

function servoText(servo) {
  const f = (r, k) => (r[k] === undefined || r[k] === null ? "–" : r[k]);
  const opt = (r, k, label) => (r[k] === undefined || r[k] === null ? "" : " ・ " + label + " " + r[k]);
  return ARM_JOINTS.map((n) => {
    const r = servo[n] || {};
    return n.padEnd(13) + " P " + f(r, "P_Coefficient") + " / I " + f(r, "I_Coefficient") + " / D " + f(r, "D_Coefficient") +
      " ・ Goal_V " + f(r, "Goal_Velocity") + " ・ Acc " + f(r, "Acceleration") +
      " ・ MaxTorque " + f(r, "Max_Torque_Limit") + opt(r, "Torque_Limit", "/") +
      opt(r, "Protection_Current", "電流制限") + opt(r, "Overload_Torque", "過負荷") +
      " ・ 位置 " + f(r, "Min_Position_Limit") + "–" + f(r, "Max_Position_Limit") +
      " ・ 負荷 " + f(r, "Present_Load") + " ・ 電流 " + f(r, "Present_Current");
  }).join("\n");
}

// -- pose-dependent floor guard (local_tools/floor_guard.py) ---------------------
// 実機はサーボが全範囲なので、この FK のチェックだけが床避け。実機でガードなし = トルク ON を拒否

function floorText(s) {
  if (s.robot === "none") return "";  // dry run: nothing to protect
  if (!s.floor_guard) return " ・ 床ガード: なし — 実機はトルク ON を拒否します (build_pose_fk_cache.py を再実行)";
  const margin = Number(s.floor_margin_cm).toFixed(0);
  const c = s.floor_clearance_cm;
  if (c === null || c === undefined || Number.isNaN(Number(c))) return " ・ 床ガード: 余裕 " + margin + " cm (測定中)";
  const cm = (v) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "–" : Number(v).toFixed(1));
  const low = Number(c) < Number(s.floor_margin_cm);
  return " ・ 床ガード: 腕の最低 " + cm(s.floor_arm_cm) + " cm ・ 手の最低 " + cm(s.floor_hand_cm) + " cm (余裕 " + margin + " cm)" +
    (s.floor_hand_any_roll ? " ・ 手は roll 軸まわりのどの向きでも最低の場所で見ています (取付の向きが未確認)" : "") +
    (s.floor_hold ? " ■ 低くなる目標を止めています" : low ? " ▲ 余裕より低い (上へは動けます)" : "");
}

// -- raw counts of the present pose -------------------------------------------

function rawText(s) {
  // pan,lift,elbow,flex,roll — the order every note and measurement is written in
  return ARM_JOINTS.map((n) => (s && s.joints && s.joints[n] && s.joints[n].raw != null ? s.joints[n].raw : "?")).join(",");
}

function copyText(text) {
  // http://<pi>:8791 is not a secure context, so navigator.clipboard may be missing there: fall back
  // to selecting a temporary field (works on a click in the browsers tried)
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text).then(() => true, () => copyBySelection(text));
  }
  return Promise.resolve(copyBySelection(text));
}

function copyBySelection(text) {
  const field = document.createElement("textarea");
  field.value = text;
  field.setAttribute("readonly", "");
  field.style.position = "fixed";
  field.style.opacity = "0";
  document.body.appendChild(field);
  field.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch (err) {
    ok = false;
  }
  field.remove();
  return ok;
}

async function copyRaw() {
  // the five raw counts; the ruler readings typed into the two fields go on the same line
  const tip = parseFloat($("measureTip").value);
  const wrist = parseFloat($("measureWrist").value);
  let text = rawText(lastState);
  if (!isNaN(tip) || !isNaN(wrist)) {
    text += "  指先 " + (isNaN(tip) ? "–" : tip) + " / 付け根 " + (isNaN(wrist) ? "–" : wrist) + " cm";
  }
  const ok = await copyText(text);
  showToast(ok ? "コピーしました: " + text : "コピーできませんでした — raw 値の行を選択してコピーしてください");
}

async function recordMeasure(part, inputId) {
  const cm = parseFloat($(inputId).value);
  if (isNaN(cm)) {
    showToast("測定値を cm で入力してください");
    return;
  }
  const label = part === "tip" ? "指先" : "手の付け根の板";
  try {
    const res = await post("/api/home/measure", { part, cm });
    const m = res.measure || {};
    const measuredCm = Number(m.height_cm);
    if (!Number.isFinite(measuredCm)) throw new Error("記録はサーバーに保存されましたが、応答に測定値がありません");
    if (m.fk_cm === null || m.fk_cm === undefined) {
      showToast(label + ": " + measuredCm.toFixed(1) + " cm を記録しました（FK なし）");
    } else {
      showToast(
        label + ": 測定 " + measuredCm.toFixed(1) + " cm / FK " + Number(m.fk_cm).toFixed(1) + " cm（差 " +
        (m.diff_cm >= 0 ? "+" : "") + Number(m.diff_cm).toFixed(1) + " cm）" + (m.ok ? " — 一致" : " — 5 cm 以上違います")
      );
    }
  } catch (err) {
    showToast("測定値: " + err.message);
  }
}

async function estop() {
  try {
    await post("/api/estop");
  } catch (err) {
    showToast("ESTOP: " + err.message);
  }
}

async function clearEstop() {
  try {
    await post("/api/estop/clear");
  } catch (err) {
    showToast("解除: " + err.message);
  }
}

async function captureLimit(joint, endpoint) {
  try {
    const res = await post("/api/limits/capture", { joint, endpoint });
    if (res.swapped) {
      showToast(
        `${joint}: 押したボタンと逆の端でした → ${res.chosen === "min" ? "min" : "max"} として記録しました`
      );
    } else {
      showToast(joint + " の " + (endpoint === "min" ? "min" : "max") + " を記録しました");
    }
  } catch (err) {
    showToast("記録: " + err.message);
  }
}

async function toggleRecord(joint) {
  const active = recordingJoint === joint;
  try {
    const res = await post("/api/limits/record", { joint, action: active ? "stop" : "start" });
    if (active) {
      const lim = res.limits[joint];
      showToast(
        `${joint} 記録完了: min=${lim.min.toFixed(1)} (raw ${lim.raw_min ?? "–"}) / ` +
          `max=${lim.max.toFixed(1)} (raw ${lim.raw_max ?? "–"})`
      );
    } else {
      showToast(`${joint} の範囲を記録中です。トルク OFF のまま両端まで動かしてから「記録停止」`);
    }
  } catch (err) {
    showToast("記録: " + err.message);
  }
}

async function saveLimitsFromUi() {
  const limits = {};
  for (const row of document.querySelectorAll(".jrow")) {
    const min = parseFloat(row.querySelector('[data-role="limmin"]').value);
    const max = parseFloat(row.querySelector('[data-role="limmax"]').value);
    if (Number.isNaN(min) || Number.isNaN(max)) continue;
    limits[row.dataset.joint] = { min, max };
  }
  try {
    await post("/api/limits", { limits });
    showToast("可動域を保存しました");
  } catch (err) {
    showToast("保存: " + err.message);
  }
}

// -- poll loop ---------------------------------------------------------------

async function pollState() {
  let snap;
  try {
    snap = await fetchJson("/api/state");
  } catch (err) {
    $("chipConn").textContent = "接続エラー";
    $("chipConn").classList.add("off");
    return;
  }
  if (!built) buildUi();
  render(snap);
}

pollState();
setInterval(pollState, 500);
