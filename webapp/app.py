"""Flask web server for the smartphone-accelerometer robot joystick.

Run with:

    python webapp/app.py            # binds 0.0.0.0:80 (needs root / CAP_NET_BIND_SERVICE)
    PORT=8080 python webapp/app.py  # alternative port

Then open ``http://<robot-ip>/`` on the phone and desktop.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from robot import RobotController  # noqa: E402

app = Flask(__name__, static_folder="static", template_folder="templates")
app.json.sort_keys = False
controller = RobotController()


def _json_body() -> dict:
    return request.get_json(silent=True) or {}


# --------------------------------------------------------------------- pages
@app.get("/")
def index():
    return render_template("index.html")


# ------------------------------------------------------------------ joystick
@app.post("/api/joystick")
def api_joystick():
    body = _json_body()
    controller.set_joystick(body.get("x", 0.0), body.get("y", 0.0), body.get("z", 0.0))
    return ("", 204)


# --------------------------------------------------------------------- state
@app.get("/api/status")
def api_status():
    data = controller.status()
    data["ports"] = controller.list_ports()
    data["events"] = list(controller.events)[-12:]
    return jsonify(data)


@app.post("/api/enable")
def api_enable():
    body = _json_body()
    state = controller.set_enabled(bool(body.get("enabled", False)))
    return jsonify({"enabled": state, "status": controller.status()})


@app.post("/api/tuning")
def api_tuning():
    body = _json_body()
    controller.set_tuning(
        body.get("speed_mm_s"),
        body.get("deadzone"),
        body.get("pose_range_mm"),
        body.get("follow_speed_mm_s"),
    )
    status = controller.status()
    return jsonify({
        "speed_mm_s": status["speed_mm_s"],
        "deadzone": status["deadzone"],
        "pose_range_mm": status["pose_range_mm"],
        "follow_speed_mm_s": status["follow_speed_mm_s"],
    })


@app.post("/api/mode")
def api_mode():
    body = _json_body()
    mode = controller.set_mode(str(body.get("mode", "pose")))
    return jsonify({"ok": True, "mode": mode, "status": controller.status()})


@app.post("/api/home")
def api_home():
    home = controller.home()
    return jsonify({
        "ok": True,
        "home_mm": [round(v * 1000.0, 1) for v in home],
        "status": controller.status(),
    })


@app.post("/api/connect")
def api_connect():
    body = _json_body()
    ok, message = controller.connect(body.get("port", ""), body.get("baud"))
    return jsonify({"ok": ok, "message": message, "status": controller.status()})


@app.post("/api/disconnect")
def api_disconnect():
    controller.disconnect()
    return jsonify({"ok": True, "status": controller.status()})


@app.post("/api/arm")
def api_arm():
    ok, message = controller.arm()
    return jsonify({"ok": ok, "message": message, "status": controller.status()})


@app.post("/api/estop")
def api_estop():
    controller.estop()
    return jsonify({"ok": True, "status": controller.status()})


@app.post("/api/reset")
def api_reset():
    ok, message = controller.reset_estop()
    return jsonify({"ok": ok, "message": message, "status": controller.status()})


@app.post("/api/sync")
def api_sync():
    body = _json_body()
    servo = body.get("servo_deg")
    if isinstance(servo, list) and len(servo) == 4:
        controller.sync_from_servo(servo)
        return jsonify({"ok": True, "status": controller.status()})
    return jsonify({"ok": False, "message": "servo_deg must be 4 numbers"}), 400


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "80"))
    ssl_cert = os.environ.get("SSL_CERT")
    ssl_key = os.environ.get("SSL_KEY")
    ssl_context = (ssl_cert, ssl_key) if ssl_cert and ssl_key else None
    scheme = "https" if ssl_context else "http"
    print(f"RAD web joystick listening on {scheme}://{host}:{port}")
    try:
        app.run(
            host=host,
            port=port,
            threaded=True,
            debug=False,
            use_reloader=False,
            ssl_context=ssl_context,
        )
    finally:
        controller.shutdown()


if __name__ == "__main__":
    main()
