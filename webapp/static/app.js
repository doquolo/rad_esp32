(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const canvas = $("stick");
  const ctx = canvas.getContext("2d");

  const TILT_RANGE_DEG = 32;       // tilt (deg) for full X/Y deflection
  const YAW_RANGE_DEG = 55;        // twist (deg) for full Z deflection
  const RANGE_G = 0.55;            // accel fallback: gravity deviation (g) for full X/Y
  const SEND_INTERVAL_MS = 25;     // ~40 Hz sensor upload
  const STATUS_INTERVAL_MS = 350;

  const state = {
    orientation: null,             // latest {alpha, beta, gamma} in degrees
    obase: null,                   // orientation calibration baseline (velocity)
    accel: null,                   // latest normalized gravity vector {x, y, z}
    base: null,                    // accel calibration baseline
    haveOrientation: false,
    sensorActive: false,
    sensorMode: "none",            // "orientation" (gyro) or "accel"
    dragging: false,
    virtual: { x: 0, y: 0 },       // forward / left
    zHold: 0,
    invertX: false,
    invertY: false,
    invertZ: false,
    mode: "pose",                  // "pose" (teach, absolute) or "velocity"
    current: { x: 0, y: 0, z: 0 }, // smoothed value shared by UI + upload
    enabled: false,
    status: null,
    portsSignature: "",
    lastSentActive: false,
    tuningReady: false,
  };

  function clamp1(v) { return Math.max(-1, Math.min(1, v)); }

  function angleDelta(a, b) {
    let d = a - b;
    while (d > 180) d -= 360;
    while (d < -180) d += 360;
    return d;
  }

  // ------------------------------------------------------------------ joystick
  function rawJoystick() {
    if (state.dragging) {
      return { x: state.virtual.x, y: state.virtual.y, z: state.zHold };
    }
    if (state.haveOrientation && state.orientation && state.obase) {
      // Tilt forward/back -> X, tilt left/right -> Y, twist -> Z (up/down).
      let fx = angleDelta(state.orientation.beta, state.obase.beta) / TILT_RANGE_DEG;
      let fy = angleDelta(state.orientation.gamma, state.obase.gamma) / TILT_RANGE_DEG;
      let fz = angleDelta(state.orientation.alpha, state.obase.alpha) / YAW_RANGE_DEG;
      if (state.invertX) fx = -fx;
      if (state.invertY) fy = -fy;
      if (state.invertZ) fz = -fz;
      return { x: clamp1(fx), y: clamp1(fy), z: clamp1(fz + state.zHold) };
    }
    if (state.sensorActive && state.accel && state.base) {
      // Accelerometer fallback: 2 tilt axes + Z buttons.
      let fx = (state.accel.y - state.base.y) / RANGE_G;
      let fy = (state.accel.x - state.base.x) / RANGE_G;
      if (state.invertX) fx = -fx;
      if (state.invertY) fy = -fy;
      return { x: clamp1(fx), y: clamp1(fy), z: state.zHold };
    }
    return { x: 0, y: 0, z: state.zHold };
  }

  // Smoothed value shared by the upload loop and the canvas.
  function currentJoystick() {
    return state.current;
  }

  // Low-pass the raw sensor target to remove IMU jitter without feeling laggy.
  function updateSmoothed(raw) {
    const alpha = state.dragging ? 1 : 0.55;
    const snap = (v) => (Math.abs(v) < 0.012 ? 0 : v);
    const c = state.current;
    c.x = snap(c.x + (raw.x - c.x) * alpha);
    c.y = snap(c.y + (raw.y - c.y) * alpha);
    c.z = snap(c.z + (raw.z - c.z) * alpha);
  }

  // ------------------------------------------------------------- sensors
  function onOrientation(event) {
    if (event.alpha == null && event.beta == null && event.gamma == null) return;
    const o = {
      alpha: event.alpha == null ? 0 : event.alpha,
      beta: event.beta == null ? 0 : event.beta,
      gamma: event.gamma == null ? 0 : event.gamma,
    };
    state.orientation = o;
    if (!state.obase) state.obase = { alpha: o.alpha, beta: o.beta, gamma: o.gamma };
    state.haveOrientation = true;
    state.sensorActive = true;
    state.sensorMode = "orientation";
    $("source-label").textContent = "Orientation active (3DOF)";
  }

  // Accelerometer fallback (only used if orientation data is unavailable).
  function onMotion(event) {
    const a = event.accelerationIncludingGravity || event.acceleration;
    if (!a || a.x === null || a.x === undefined) return;
    state.accel = { x: a.x / 9.81, y: a.y / 9.81, z: a.z / 9.81 };
    if (!state.base) state.base = { x: state.accel.x, y: state.accel.y };
    state.sensorActive = true;
    if (!state.haveOrientation) {
      state.sensorMode = "accel";
      $("source-label").textContent = "Accelerometer active (2D tilt + Z buttons)";
    }
  }

  function showHint(html) {
    const el = $("motion-hint");
    el.innerHTML = html || "";
    el.classList.toggle("hidden", !html);
  }

  function attachSensors() {
    window.addEventListener("deviceorientation", onOrientation, { passive: true });
    window.addEventListener("devicemotion", onMotion, { passive: true });
  }

  function initMotion() {
    const hasOrientation = typeof DeviceOrientationEvent !== "undefined";
    const hasMotion = typeof DeviceMotionEvent !== "undefined";
    if (!hasOrientation && !hasMotion) {
      $("source-label").textContent = "No motion sensor — drag the joystick";
      return;
    }
    const needsPermission =
      (hasOrientation && typeof DeviceOrientationEvent.requestPermission === "function") ||
      (hasMotion && typeof DeviceMotionEvent.requestPermission === "function");

    if (!needsPermission) {
      attachSensors();
      $("source-label").textContent = "Waiting for motion sensor…";
      if (window.isSecureContext === false) {
        showHint(
          "Motion sensors are blocked on insecure <code>http://</code> pages in modern mobile " +
          "browsers. Serve the app over <code>https://</code> to use the phone sensors " +
          "(the on-screen pad still works)."
        );
      }
      return;
    }

    // iOS 13+: permission must be requested from a user gesture.
    $("btn-permission").classList.remove("hidden");
    if (window.isSecureContext === false) {
      $("source-label").textContent = "HTTPS required for motion";
      showHint(
        "iOS/Chrome block motion sensors on plain <code>http://</code>. Open this page over " +
        "<code>https://</code> (a self-signed cert is fine — see <code>webapp/README.md</code>), " +
        "then tap <em>Enable motion sensor</em>. Meanwhile, drag the on-screen pad."
      );
    } else {
      $("source-label").textContent = "Tap “Enable motion sensor”";
    }
  }

  // Called straight from the tap handler so the iOS prompt is allowed.
  function requestPermission() {
    const pending = [];
    try {
      if (typeof DeviceOrientationEvent !== "undefined" &&
          typeof DeviceOrientationEvent.requestPermission === "function") {
        pending.push(DeviceOrientationEvent.requestPermission());
      }
      if (typeof DeviceMotionEvent !== "undefined" &&
          typeof DeviceMotionEvent.requestPermission === "function") {
        pending.push(DeviceMotionEvent.requestPermission());
      }
    } catch (err) {
      // fall through to the denied hint below
    }

    if (pending.length === 0) {
      attachSensors();
      $("btn-permission").classList.add("hidden");
      $("source-label").textContent = "Waiting for motion sensor…";
      return;
    }

    Promise.allSettled(pending).then((settled) => {
      const granted = settled.some((r) => r.status === "fulfilled" && r.value === "granted");
      if (granted) {
        attachSensors();
        $("btn-permission").classList.add("hidden");
        showHint("");
        $("source-label").textContent = "Waiting for motion sensor…";
      } else {
        $("source-label").textContent = "Motion permission denied";
        showHint(
          "Motion access was denied. On iOS enable <em>Settings › Safari › Motion &amp; Orientation " +
          "Access</em>, reload, then tap <em>Enable motion sensor</em> again. Make sure the page is " +
          "opened over <code>https://</code>."
        );
      }
    });
  }

  // ------------------------------------------------------------------ canvas
  const CX = canvas.width / 2;
  const CY = canvas.height / 2;
  const RADIUS = canvas.width * 0.38;

  function drawStick() {
    const js = currentJoystick();
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // outer ring
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(120, 160, 220, 0.25)";
    ctx.beginPath();
    ctx.arc(CX, CY, RADIUS, 0, Math.PI * 2);
    ctx.stroke();

    // deadzone ring
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "rgba(120, 160, 220, 0.16)";
    ctx.beginPath();
    ctx.arc(CX, CY, RADIUS * 0.16, 0, Math.PI * 2);
    ctx.stroke();

    // crosshair
    ctx.strokeStyle = "rgba(120, 160, 220, 0.14)";
    ctx.beginPath();
    ctx.moveTo(CX - RADIUS, CY);
    ctx.lineTo(CX + RADIUS, CY);
    ctx.moveTo(CX, CY - RADIUS);
    ctx.lineTo(CX, CY + RADIUS);
    ctx.stroke();

    // Z gauge (vertical) on the right edge
    const gaugeX = canvas.width - 26;
    const gTop = CY - RADIUS;
    const gBottom = CY + RADIUS;
    ctx.fillStyle = "rgba(120, 160, 220, 0.16)";
    ctx.fillRect(gaugeX - 4, gTop, 8, gBottom - gTop);
    const zy = CY - js.z * RADIUS;
    ctx.fillStyle = Math.abs(js.z) > 0.02 ? "#35e0c8" : "rgba(140, 170, 220, 0.5)";
    ctx.fillRect(gaugeX - 8, zy - 6, 16, 12);
    ctx.fillStyle = "rgba(200, 220, 255, 0.6)";
    ctx.font = "14px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Z", gaugeX, gBottom + 24);

    // handle position: forward -> up, left -> left
    const px = CX - js.y * RADIUS;
    const py = CY - js.x * RADIUS;
    const active = Math.hypot(js.x, js.y) > 0.02 || Math.abs(js.z) > 0.02;

    // glow
    const grad = ctx.createRadialGradient(px, py, 4, px, py, 60);
    grad.addColorStop(0, active ? "rgba(53,224,200,0.85)" : "rgba(74,156,255,0.55)");
    grad.addColorStop(1, "rgba(53,224,200,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(px, py, 60, 0, Math.PI * 2);
    ctx.fill();

    // handle
    ctx.fillStyle = active ? "#35e0c8" : "#4a9cff";
    ctx.beginPath();
    ctx.arc(px, py, 26, 0, Math.PI * 2);
    ctx.fill();
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(255,255,255,0.55)";
    ctx.stroke();

    $("read-x").textContent = js.x.toFixed(2);
    $("read-y").textContent = js.y.toFixed(2);
    $("read-z").textContent = js.z.toFixed(2);
  }

  function loopDraw() {
    drawStick();
    requestAnimationFrame(loopDraw);
  }

  // ------------------------------------------------------------ pointer input
  function pointerToNormalized(ev) {
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    let dx = (x - CX) / RADIUS;
    let dy = (y - CY) / RADIUS;
    const mag = Math.hypot(dx, dy);
    if (mag > 1) { dx /= mag; dy /= mag; }
    return { x: -dy, y: -dx };      // forward = up, left = left
  }

  canvas.addEventListener("pointerdown", (ev) => {
    state.dragging = true;
    canvas.setPointerCapture(ev.pointerId);
    const p = pointerToNormalized(ev);
    state.virtual.x = p.x;
    state.virtual.y = p.y;
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!state.dragging) return;
    const p = pointerToNormalized(ev);
    state.virtual.x = p.x;
    state.virtual.y = p.y;
  });
  const endDrag = () => {
    state.dragging = false;
    state.virtual.x = 0;
    state.virtual.y = 0;
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("pointerleave", (ev) => { if (state.dragging) endDrag(); });

  // -------------------------------------------------------------------- upload
  function sendJoystick(js) {
    fetch("/api/joystick", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x: js.x, y: js.y, z: js.z }),
      keepalive: true,
    }).catch(() => {});
  }

  setInterval(() => {
    updateSmoothed(rawJoystick());
    const js = currentJoystick();
    const active =
      Math.abs(js.x) > 0.015 || Math.abs(js.y) > 0.015 || Math.abs(js.z) > 0.015;
    if (active || state.lastSentActive) {
      sendJoystick(js);
    }
    state.lastSentActive = active;
  }, SEND_INTERVAL_MS);

  // -------------------------------------------------------------------- status
  function setBadge(el, text, cls) {
    el.textContent = text;
    el.className = "badge " + cls;
  }

  // Teach-mode hero panel vs velocity controls.
  function applyModeUI(mode) {
    const teach = mode === "pose";
    state.mode = mode;
    $("mode-select").value = mode;
    $("teach-panel").classList.toggle("hidden", !teach);
    $("velocity-controls").classList.toggle("hidden", teach);
  }

  function updateStatus(s) {
    state.status = s;

    if (s.connected) setBadge($("badge-link"), "UART: " + s.port, "on");
    else if (s.dry_run) setBadge($("badge-link"), "SIM (dry-run)", "warn");
    else setBadge($("badge-link"), "UART: off", "off");

    if (s.armed) setBadge($("badge-arm"), "Armed", "armed");
    else setBadge($("badge-arm"), "Disarmed", "off");

    if (s.enabled) setBadge($("badge-enable"), "Control ON", "on");
    else setBadge($("badge-enable"), "Idle", "off");

    const estop = $("badge-estop");
    if (s.estop) { estop.classList.remove("hidden"); setBadge(estop, "E-STOP", "danger"); }
    else { estop.classList.add("hidden"); }

    const btnEnable = $("btn-enable");
    state.enabled = s.enabled;
    btnEnable.classList.toggle("on", s.enabled);
    btnEnable.textContent = s.enabled ? "Control enabled · tap to stop" : "Enable control";

    $("tele-tcp").textContent = `${s.tcp_mm[0]}, ${s.tcp_mm[1]}, ${s.tcp_mm[2]}`;
    $("tele-servo").textContent = s.servo_deg.map((v) => v.toFixed(1)).join(" · ");
    $("tele-loop").textContent = `${s.loop_hz.toFixed(0)} Hz`;
    $("tele-cmd").textContent = String(s.command_count);
    $("tele-error").textContent = s.last_error || "";
    $("tele-last").textContent = s.last_command || "";

    // Ports dropdown (rebuild only when the list changes)
    const ports = s.ports || [];
    const sig = ports.join("|");
    if (sig !== state.portsSignature) {
      state.portsSignature = sig;
      const sel = $("port-select");
      const prev = sel.value || s.port;
      sel.innerHTML = "";
      if (ports.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No serial ports";
        sel.appendChild(opt);
      } else {
        ports.forEach((p) => {
          const opt = document.createElement("option");
          opt.value = p;
          opt.textContent = p;
          sel.appendChild(opt);
        });
      }
      if (ports.includes(prev)) sel.value = prev;
      else if (s.port && ports.includes(s.port)) sel.value = s.port;
    }

    if (!state.tuningReady) {
      state.tuningReady = true;
      $("speed").value = s.speed_mm_s;
      $("speed-val").textContent = s.speed_mm_s.toFixed(0);
      $("deadzone").value = s.deadzone;
      $("deadzone-val").textContent = s.deadzone.toFixed(2);
      $("sensitivity").value = s.pose_range_mm;
      $("sensitivity-val").textContent = s.pose_range_mm.toFixed(0);
      $("follow-speed").value = s.follow_speed_mm_s;
      $("follow-speed-val").textContent = s.follow_speed_mm_s.toFixed(0);
    }
    applyModeUI(s.mode);
  }

  async function pollStatus() {
    try {
      const res = await fetch("/api/status");
      if (res.ok) updateStatus(await res.json());
    } catch (err) {
      setBadge($("badge-link"), "server offline", "danger");
    }
    setTimeout(pollStatus, STATUS_INTERVAL_MS);
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    return res.json();
  }

  // ------------------------------------------------------------------ controls
  $("btn-permission").addEventListener("click", requestPermission);

  function recenterSensor() {
    let kind = null;
    if (state.haveOrientation && state.orientation) {
      state.obase = { ...state.orientation };
      kind = "orientation";
    }
    if (state.accel) {
      state.base = { x: state.accel.x, y: state.accel.y };
      kind = kind || "accel";
    }
    return kind;
  }

  function resetSmooth() {
    state.current.x = 0;
    state.current.y = 0;
    state.current.z = 0;
    state.lastSentActive = false;
  }

  $("btn-center").addEventListener("click", () => {
    const kind = recenterSensor();
    resetSmooth();
    $("source-label").textContent = kind ? "Tilt centered" : "No sensor sample yet";
  });

  $("btn-home").addEventListener("click", async () => {
    const kind = recenterSensor();
    resetSmooth();
    try {
      const data = await postJson("/api/home", {});
      if (data.status) updateStatus(data.status);
    } catch (err) { /* ignore */ }
    $("source-label").textContent = kind
      ? "Homed — neutral captured, mirror ready"
      : "No sensor sample yet";
  });

  $("mode-select").addEventListener("change", async (e) => {
    const mode = e.target.value;
    applyModeUI(mode);
    resetSmooth();
    try {
      const data = await postJson("/api/mode", { mode });
      if (data.status) updateStatus(data.status);
    } catch (err) { /* ignore */ }
    $("source-label").textContent =
      mode === "pose"
        ? "Teaching mode — tap Home, then mirror your hand"
        : "Velocity mode";
  });

  $("sensitivity").addEventListener("input", (e) => {
    $("sensitivity-val").textContent = e.target.value;
    postJson("/api/tuning", { pose_range_mm: Number(e.target.value) }).catch(() => {});
  });

  $("follow-speed").addEventListener("input", (e) => {
    $("follow-speed-val").textContent = e.target.value;
    postJson("/api/tuning", { follow_speed_mm_s: Number(e.target.value) }).catch(() => {});
  });

  $("invert-x").addEventListener("change", (e) => { state.invertX = e.target.checked; });
  $("invert-y").addEventListener("change", (e) => { state.invertY = e.target.checked; });
  $("invert-z").addEventListener("change", (e) => { state.invertZ = e.target.checked; });

  $("btn-enable").addEventListener("click", async () => {
    const next = !state.enabled;
    try {
      const data = await postJson("/api/enable", { enabled: next });
      if (data.status) updateStatus(data.status);
    } catch (err) { /* ignore */ }
  });

  // Z hold buttons
  const bindHold = (el, value) => {
    const start = (ev) => { ev.preventDefault(); state.zHold = value; };
    const stop = () => { if (state.zHold === value) state.zHold = 0; };
    el.addEventListener("pointerdown", start);
    el.addEventListener("pointerup", stop);
    el.addEventListener("pointerleave", stop);
    el.addEventListener("pointercancel", stop);
  };
  bindHold($("btn-z-up"), 1);
  bindHold($("btn-z-down"), -1);

  // Sliders
  $("speed").addEventListener("input", (e) => {
    $("speed-val").textContent = e.target.value;
    postJson("/api/tuning", { speed_mm_s: Number(e.target.value) }).catch(() => {});
  });
  $("deadzone").addEventListener("input", (e) => {
    $("deadzone-val").textContent = Number(e.target.value).toFixed(2);
    postJson("/api/tuning", { deadzone: Number(e.target.value) }).catch(() => {});
  });

  // Connection
  $("btn-refresh").addEventListener("click", pollStatus);
  $("btn-connect").addEventListener("click", async () => {
    const port = $("port-select").value;
    $("conn-msg").textContent = "Connecting…";
    try {
      const data = await postJson("/api/connect", { port });
      $("conn-msg").textContent = data.message || "";
      if (data.status) updateStatus(data.status);
    } catch (err) {
      $("conn-msg").textContent = "Connect failed";
    }
  });
  $("btn-arm").addEventListener("click", async () => {
    try {
      const data = await postJson("/api/arm", {});
      $("conn-msg").textContent = data.message || "";
      if (data.status) updateStatus(data.status);
    } catch (err) {
      $("conn-msg").textContent = "Arm failed";
    }
  });
  $("btn-reset").addEventListener("click", async () => {
    try {
      const data = await postJson("/api/reset", {});
      $("conn-msg").textContent = data.message || "";
      if (data.status) updateStatus(data.status);
    } catch (err) { /* ignore */ }
  });
  $("btn-estop").addEventListener("click", async () => {
    try {
      const data = await postJson("/api/estop", {});
      if (data.status) updateStatus(data.status);
      $("conn-msg").textContent = "EMERGENCY STOP sent";
    } catch (err) { /* ignore */ }
  });

  // ------------------------------------------------------------------- start
  initMotion();
  loopDraw();
  pollStatus();
})();
