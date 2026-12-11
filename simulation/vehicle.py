"""Planar vehicle geometry and ideal X-pattern Mecanum kinematics."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    def offset(self, forward, left):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * forward - s * left, self.y + s * forward + c * left


@dataclass(frozen=True)
class BodyMotion:
    forward_m_s: float
    left_m_s: float
    yaw_rad_s: float

    @property
    def turn_radius_m(self):
        if abs(self.yaw_rad_s) < 1e-12:
            return math.inf
        return math.hypot(self.forward_m_s, self.left_m_s) / abs(self.yaw_rad_s)

    def advance(self, pose, dt):
        change = self.yaw_rad_s * dt
        half = change / 2
        # Integrate constant body-frame velocity along the arc.
        scale = dt * math.sin(half) / half if half else dt
        midpoint = Pose(pose.x, pose.y, pose.yaw + half)
        x, y = midpoint.offset(scale * self.forward_m_s, scale * self.left_m_s)
        return Pose(x, y, pose.yaw + change)


@dataclass(frozen=True)
class CameraPose:
    x: float
    y: float
    z: float
    yaw: float
    pitch: float


@dataclass(frozen=True)
class Footprint:
    name: str
    x: float
    y: float
    length: float
    width: float

    @property
    def radius(self):
        return math.hypot(abs(self.x) + self.length / 2, abs(self.y) + self.width / 2)

    def corners(self, pose):
        return tuple(pose.offset(self.x + x * self.length / 2, self.y + y * self.width / 2)
                     for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)))

    def hits(self, pose, track_size, obstacle_center, obstacle_size):
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        x, y = pose.offset(self.x, self.y)
        half_length, half_width = self.length / 2, self.width / 2
        radius_x = abs(c) * half_length + abs(s) * half_width
        radius_y = abs(s) * half_length + abs(c) * half_width
        if not (radius_x < x < track_size[0] - radius_x and radius_y < y < track_size[1] - radius_y):
            return True
        dx, dy = x - obstacle_center[0], y - obstacle_center[1]
        obstacle_x, obstacle_y = (size / 2 for size in obstacle_size)
        # The two track axes and the two rotated vehicle axes separate the rectangles.
        return (abs(dx) <= obstacle_x + radius_x and abs(dy) <= obstacle_y + radius_y
                and abs(c * dx + s * dy) <= half_length + abs(c) * obstacle_x + abs(s) * obstacle_y
                and abs(-s * dx + c * dy) <= half_width + abs(s) * obstacle_x + abs(c) * obstacle_y)


@dataclass(frozen=True)
class Vehicle:
    length_m: float
    width_m: float
    full_command_speed_m_s: float
    response_time_s: float
    effective_track_m: float | None = None
    wheelbase_m: float | None = None
    wheel_track_m: float | None = None
    wheel_radius_m: float | None = None
    wheel_inner_extent_m: float | None = None
    wheel_outer_extent_m: float | None = None
    body_x_m: float = 0.0
    camera_x_m: float = 0.0
    camera_y_m: float = 0.0
    camera_z_m: float = 0.0
    camera_yaw_rad: float = 0.0
    camera_pitch_rad: float = 0.0

    def __post_init__(self):
        dimensions = (self.length_m, self.width_m, self.full_command_speed_m_s, self.response_time_s)
        if not all(math.isfinite(value) and value > 0 for value in dimensions):
            raise ValueError('Dimensions and vehicle dynamics must be finite and positive')
        wheel_geometry = (self.wheelbase_m, self.wheel_track_m, self.wheel_radius_m,
                          self.wheel_inner_extent_m, self.wheel_outer_extent_m)
        if all(value is None for value in wheel_geometry):
            if self.effective_track_m is None or not math.isfinite(self.effective_track_m) or self.effective_track_m <= 0:
                raise ValueError('Provide wheel geometry or a positive legacy effective track')
        elif not all(value is not None and math.isfinite(value) and value > 0 for value in wheel_geometry):
            raise ValueError('Provide all five wheel dimensions as positive values')
        elif self.effective_track_m is not None:
            raise ValueError('Choose Mecanum geometry or a legacy effective track')
        if not all(math.isfinite(value) for value in (
            self.body_x_m, self.camera_x_m, self.camera_y_m, self.camera_z_m,
            self.camera_yaw_rad, self.camera_pitch_rad
        )) or self.camera_z_m < 0:
            raise ValueError('Invalid body or camera position')

    @property
    def yaw_lever_m(self):
        if self.effective_track_m is not None:
            return self.effective_track_m / 2
        return (self.wheelbase_m + self.wheel_track_m) / 2

    def motion(self, wheel_speeds):
        lf, lr, rf, rr = wheel_speeds
        forward = (lf + lr + rf + rr) / 4
        yaw = (-lf - lr + rf + rr) / (4 * self.yaw_lever_m)
        left = (-lf + lr + rf - rr) / 4 if self.effective_track_m is None else 0.0
        return BodyMotion(forward, left, yaw)

    def footprints(self):
        body = Footprint('body', self.body_x_m, 0.0, self.length_m, self.width_m)
        if self.wheelbase_m is None:
            return (body,)
        width = self.wheel_inner_extent_m + self.wheel_outer_extent_m
        center_y = self.wheel_track_m / 2 + (self.wheel_outer_extent_m - self.wheel_inner_extent_m) / 2
        return (body, *(Footprint(name, front * self.wheelbase_m / 2, left * center_y,
                                  2 * self.wheel_radius_m, width)
                        for name, front, left in (('left_front', 1, 1), ('left_rear', -1, 1),
                                                  ('right_front', 1, -1), ('right_rear', -1, -1))))

    def camera_pose(self, pose):
        x, y = pose.offset(self.camera_x_m, self.camera_y_m)
        return CameraPose(x, y, self.camera_z_m, pose.yaw + self.camera_yaw_rad, self.camera_pitch_rad)
