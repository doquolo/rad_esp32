from __future__ import annotations

import math
from pathlib import Path

from invkin import _cross, _unit


class PyBulletViewer:
    """URDF viewer that can render into Tk or open the PyBullet GUI."""

    def __init__(self, on_pick=None):
        self.p = None
        self.client = None
        self.robot_id = None
        self.joint_ids: list[int] = []
        self.urdf_path: str | None = None
        self.on_pick = on_pick
        self.mode = "embedded"
        self.camera_distance = 0.48
        self.camera_yaw = 45.0
        self.camera_pitch = -30.0
        self.camera_target = (0.0, 0.0, 0.1)
        self.workspace_reach = 0.0
        self.workspace_origin = (0.0, 0.0, 0.0)
        self.workspace_ids: list[int] = []
        self._last_mouse_down = False
        self.trajectory_ids: list[int] = []
        self.point_ids: list[int] = []

    @property
    def loaded(self) -> bool:
        return (
            self.robot_id is not None
            and self.client is not None
            and self._is_connected()
        )

    def _is_connected(self) -> bool:
        if not self.p or self.client is None:
            return False
        try:
            return bool(self.p.isConnected(physicsClientId=self.client))
        except Exception:
            return False

    def load(self, path: str, joint_count: int, mode: str | None = None) -> list[str]:
        if mode is not None and mode not in ("embedded", "external"):
            raise ValueError(f"Unknown viewer mode: {mode}")
        selected_mode = mode or self.mode
        try:
            import pybullet as p  # type: ignore
        except ImportError as exc:
            raise RuntimeError("3D view requires pybullet. Install it with: pip install pybullet") from exc
        self.close()
        self.mode = selected_mode
        self.p = p
        connection_mode = p.GUI if selected_mode == "external" else p.DIRECT
        self.client = p.connect(connection_mode)
        if self.client < 0:
            raise RuntimeError("Could not start the PyBullet viewer.")
        resolved_path = str(Path(path).resolve())
        p.setAdditionalSearchPath(str(Path(resolved_path).parent), physicsClientId=self.client)
        if selected_mode == "external":
            p.setGravity(0, 0, -9.81, physicsClientId=self.client)
            p.setTimeStep(1.0 / 240.0, physicsClientId=self.client)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1, physicsClientId=self.client)
        self.robot_id = p.loadURDF(
            resolved_path, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=self.client
        )
        self.urdf_path = resolved_path
        self.joint_ids = []
        names = []
        for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            info = p.getJointInfo(self.robot_id, i, physicsClientId=self.client)
            if info[2] == p.JOINT_REVOLUTE:
                self.joint_ids.append(i)
                names.append(info[1].decode("utf-8", errors="replace"))
        if len(self.joint_ids) < joint_count:
            self.close()
            raise RuntimeError(f"URDF has {len(names)} revolute joints; {joint_count} required.")
        if selected_mode == "external":
            p.resetDebugVisualizerCamera(
                cameraDistance=self.camera_distance, cameraYaw=self.camera_yaw,
                cameraPitch=self.camera_pitch, cameraTargetPosition=self.camera_target,
                physicsClientId=self.client
            )
        return names[:max(joint_count, min(5, len(names)))]

    def set_angles(self, angles: dict[int, float]) -> None:
        if not self.loaded or not self.p:
            return
        for idx, degrees in angles.items():
            if 1 <= idx <= len(self.joint_ids):
                self.p.resetJointState(
                    self.robot_id, self.joint_ids[idx - 1], math.radians(degrees),
                    physicsClientId=self.client
                )
        if self.mode == "external":
            self.p.stepSimulation(physicsClientId=self.client)

    def set_trajectory(self, points) -> None:
        if not self.loaded or not self.p or self.mode != "external":
            return
        for debug_id in self.trajectory_ids + self.point_ids:
            self.p.removeUserDebugItem(debug_id, physicsClientId=self.client)
        self.trajectory_ids, self.point_ids = [], []
        pts = [tuple(point) for point in points]
        for first, second in zip(pts, pts[1:]):
            self.trajectory_ids.append(self.p.addUserDebugLine(
                first, second, lineColorRGB=[0.1, 0.8, 0.35], lineWidth=3, lifeTime=0,
                physicsClientId=self.client
            ))
        for point in pts:
            self.point_ids.append(self.p.addUserDebugText(
                "•", point, textColorRGB=[1, 0.5, 0], textSize=1.5, lifeTime=0,
                physicsClientId=self.client
            ))

    def set_workspace(self, reach: float, origin: tuple[float, float, float]) -> None:
        if not self.loaded or not self.p:
            self.workspace_ids = []
            return
        for debug_id in self.workspace_ids:
            self.p.removeUserDebugItem(debug_id, physicsClientId=self.client)
        self.workspace_ids = []
        self.workspace_reach = max(0.0, reach)
        self.workspace_origin = origin
        if self.workspace_reach == 0 or self.mode != "external":
            return
        for polyline in self._workspace_polylines():
            for first, second in zip(polyline, polyline[1:]):
                self.workspace_ids.append(self.p.addUserDebugLine(
                    first, second, lineColorRGB=(0.15, 0.65, 0.9), lineWidth=1,
                    lifeTime=0, physicsClientId=self.client
                ))

    def _workspace_polylines(self) -> list[list[tuple[float, float, float]]]:
        reach = self.workspace_reach
        ox, oy, oz = self.workspace_origin

        def point(theta: float, phi: float) -> tuple[float, float, float]:
            return (
                ox + reach * math.sin(theta) * math.cos(phi),
                oy + reach * math.sin(theta) * math.sin(phi),
                oz + reach * math.cos(theta),
            )

        lines = []
        for latitude in range(1, 6):
            theta = math.pi * latitude / 6
            lines.append([point(theta, 2 * math.pi * i / 48) for i in range(49)])
        for longitude in range(12):
            phi = 2 * math.pi * longitude / 12
            lines.append([point(math.pi * i / 24, phi) for i in range(25)])
        return lines

    def project_workspace(self, width: int, height: int) -> list[list[tuple[float, float]]]:
        if not self.loaded or self.mode != "embedded" or self.workspace_reach <= 0:
            return []
        width, height = max(1, width), max(1, height)
        yaw, pitch = math.radians(self.camera_yaw), math.radians(self.camera_pitch)
        forward = _unit((
            -math.cos(yaw) * math.cos(pitch),
            -math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
        ))
        right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
        up = _unit(_cross(right, forward))
        camera = tuple(
            self.camera_target[i] - forward[i] * self.camera_distance for i in range(3)
        )
        half_fov = math.tan(math.radians(48) / 2)

        def project(point: tuple[float, float, float]) -> tuple[float, float]:
            relative = tuple(point[i] - camera[i] for i in range(3))
            depth = sum(relative[i] * forward[i] for i in range(3))
            if depth <= 0:
                return -width, -height
            horizontal = sum(relative[i] * right[i] for i in range(3))
            vertical = sum(relative[i] * up[i] for i in range(3))
            ndc_x = horizontal / (depth * half_fov * width / height)
            ndc_y = vertical / (depth * half_fov)
            return (width * (ndc_x + 1) / 2, height * (1 - ndc_y) / 2)

        return [
            [project(point) for point in polyline]
            for polyline in self._workspace_polylines()
        ]

    def render_frame(self, width: int, height: int) -> bytes | None:
        if not self.loaded or not self.p or self.mode != "embedded":
            return None
        width, height = max(1, width), max(1, height)
        view = self.p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=self.camera_target, distance=self.camera_distance,
            yaw=self.camera_yaw, pitch=self.camera_pitch, roll=0,
            upAxisIndex=2
        )
        projection = self.p.computeProjectionMatrixFOV(
            fov=48, aspect=width / height, nearVal=0.01, farVal=3.0
        )
        image = self.p.getCameraImage(
            width, height, viewMatrix=view, projectionMatrix=projection,
            renderer=self.p.ER_TINY_RENDERER, physicsClientId=self.client
        )
        rgba = image[2]
        if hasattr(rgba, "reshape"):
            rgb = rgba.reshape(-1, 4)[:, :3].tobytes()
        else:
            rgb = bytes(channel for index, channel in enumerate(rgba) if index % 4 != 3)
        return f"P6\n{width} {height}\n255\n".encode("ascii") + rgb

    def orbit(self, dx: float, dy: float) -> None:
        self.camera_yaw = (self.camera_yaw + dx * 0.6) % 360
        self.camera_pitch = max(-80.0, min(-5.0, self.camera_pitch + dy * 0.5))
        if self.loaded and self.mode == "external" and self.p:
            self.p.resetDebugVisualizerCamera(
                self.camera_distance, self.camera_yaw, self.camera_pitch,
                self.camera_target, physicsClientId=self.client
            )

    def zoom(self, delta: float) -> None:
        self.camera_distance = max(0.16, min(1.5, self.camera_distance * (1 - delta)))
        if self.loaded and self.mode == "external" and self.p:
            self.p.resetDebugVisualizerCamera(
                self.camera_distance, self.camera_yaw, self.camera_pitch,
                self.camera_target, physicsClientId=self.client
            )

    def pick_point(self, mouse_x: int, mouse_y: int, width: int, height: int, plane_z: float):
        if not self.loaded or not self.on_pick:
            return
        width, height = max(width, 1), max(height, 1)
        yaw, pitch = math.radians(self.camera_yaw), math.radians(self.camera_pitch)
        forward = _unit((
            -math.cos(yaw) * math.cos(pitch),
            -math.sin(yaw) * math.cos(pitch),
            math.sin(pitch)
        ))
        right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
        up = _unit(_cross(right, forward))
        camera = tuple(
            self.camera_target[index] - forward[index] * self.camera_distance
            for index in range(3)
        )
        fov_scale = math.tan(math.radians(48) / 2)
        ndc_x = 2 * mouse_x / width - 1
        ndc_y = 1 - 2 * mouse_y / height
        direction = _unit(tuple(
            forward[index] + right[index] * ndc_x * width / height * fov_scale
            + up[index] * ndc_y * fov_scale
            for index in range(3)
        ))
        if abs(direction[2]) < 1e-9:
            return
        distance = (plane_z - camera[2]) / direction[2]
        if distance <= 0:
            return
        self.on_pick(tuple(camera[index] + distance * direction[index] for index in range(3)))

    def poll_pick(self, plane_z: float) -> None:
        if not self.loaded or not self.p or not self.on_pick or self.mode != "external":
            return
        try:
            events = self.p.getMouseEvents(physicsClientId=self.client)
            down = getattr(self.p, "MOUSE_BUTTON_IS_DOWN", 1)
            for event in events:
                if len(event) < 5 or event[0] != 2 or event[3] != 0 or not (event[4] & down):
                    continue
                if self._last_mouse_down:
                    continue
                point = self._screen_point_on_plane(event[1], event[2], plane_z)
                if point is not None:
                    self.on_pick(point)
                self._last_mouse_down = True
                return
            self._last_mouse_down = False
        except Exception:
            self._last_mouse_down = False

    def _screen_point_on_plane(self, mouse_x: int, mouse_y: int, plane_z: float):
        info = self.p.getDebugVisualizerCamera(physicsClientId=self.client)
        width, height, projection = info[0], info[1], info[3]
        target = tuple(info[11])
        forward = _unit(tuple(info[5]))
        distance = float(info[10])
        camera = tuple(target[i] - forward[i] * distance for i in range(3))
        world_up = (0.0, 0.0, 1.0)
        right = _unit(_cross(forward, world_up))
        up = _unit(_cross(right, forward))
        ndc_x = 2.0 * float(mouse_x) / max(width, 1) - 1.0
        ndc_y = 1.0 - 2.0 * float(mouse_y) / max(height, 1)
        fx, fy = float(projection[0]), float(projection[5])
        direction = _unit(tuple(forward[i] + right[i] * ndc_x / fx + up[i] * ndc_y / fy
                                for i in range(3)))
        if abs(direction[2]) < 1e-9:
            return None
        t = (plane_z - camera[2]) / direction[2]
        if t <= 0:
            return None
        return tuple(camera[i] + t * direction[i] for i in range(3))

    def close(self) -> None:
        if self._is_connected():
            try:
                self.p.disconnect(physicsClientId=self.client)
            except Exception:
                pass
        self.p = None
        self.client = None
        self.robot_id = None
        self.joint_ids = []
        self.urdf_path = None
        self.workspace_reach = 0.0
        self.workspace_ids = []
        self.trajectory_ids, self.point_ids = [], []
