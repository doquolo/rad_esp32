from __future__ import annotations

import queue
import re
import threading
import time

try:
    import serial  # type: ignore
    from serial.tools import list_ports  # type: ignore
except Exception:
    serial = None
    list_ports = None

class SerialLink:
    """Serial reader thread; Tkinter is only touched through the event queue."""
    def __init__(self, on_event):
        self.on_event = on_event
        self.ser = None
        self.reader: threading.Thread | None = None
        self.stop_reader = threading.Event()
        self.rx_ack: queue.Queue[str] = queue.Queue()
        self.write_lock = threading.Lock()
        self.id_lock = threading.Lock()
        self.request_id = 0

    @property
    def connected(self) -> bool:
        return bool(self.ser and self.ser.is_open)

    def connect(self, port: str, baud: int) -> None:
        if serial is None:
            raise RuntimeError("Chưa cài pyserial. Chạy: pip install -r requirements.txt")
        self.disconnect()
        self.ser = serial.Serial(port=port, baudrate=baud, timeout=0.1, write_timeout=1.0)
        self.stop_reader.clear()
        self.reader = threading.Thread(target=self._read_loop, daemon=True, name="uart-reader")
        self.reader.start()
        self.on_event(("status", f"Đã kết nối {port} @ {baud}; chờ ESP32 READY…"))

    def disconnect(self) -> None:
        self.stop_reader.set()
        s = self.ser
        self.ser = None
        if s:
            try:
                if s.is_open:
                    s.close()
            except Exception:
                pass

    def _read_loop(self) -> None:
        while not self.stop_reader.is_set():
            s = self.ser
            if not s or not s.is_open:
                break
            try:
                raw = s.readline()
                if raw:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line:
                        self.rx_ack.put(line)
                        self.on_event(("rx", line))
            except Exception as exc:
                if not self.stop_reader.is_set():
                    self.on_event(("error", f"Lỗi UART khi đọc: {exc}"))
                break

    def send(self, command: str) -> int:
        """Send a command with a request ID so delayed ACKs cannot match a later command."""
        s = self.ser
        if not s or not s.is_open:
            raise RuntimeError("Chưa kết nối UART.")
        with self.id_lock:
            self.request_id = (self.request_id % 9999) + 1
            request_id = self.request_id
        framed = f"@{request_id} {command.strip()}"
        data = (framed + "\n").encode("ascii", errors="strict")
        with self.write_lock:
            s.write(data)
            s.flush()
        self.on_event(("tx", framed))
        return request_id

    def send_and_wait_ack(self, command: str, timeout: float, cancel: threading.Event) -> str:
        request_id = self.send(command)
        expected = re.compile(rf"^OK\s+@{request_id}(?:\s|$)", re.IGNORECASE)
        rejected = re.compile(rf"^ERR\s+@{request_id}(?:\s|$)", re.IGNORECASE)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cancel.is_set():
                raise InterruptedError("Đã dừng chu trình.")
            try:
                reply = self.rx_ack.get(timeout=min(0.1, max(0.01, deadline - time.monotonic())))
            except queue.Empty:
                continue
            if expected.match(reply):
                return reply
            if rejected.match(reply):
                raise RuntimeError(f"ESP32 trả về: {reply}")
            if reply.upper().startswith("EVENT ESTOP"):
                raise RuntimeError(f"ESP32 báo dừng khẩn cấp: {reply}")
            # Delayed ACKs for jog/STOP/older requests are ignored by request ID.
        raise TimeoutError(f"Không nhận được ACK trong {timeout:g}s cho lệnh: {command}")

