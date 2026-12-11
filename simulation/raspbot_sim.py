"""Planar Raspbot track simulation with configurable geometry and lap scoring."""

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from raspbot_receiver import DEFAULT_INNER_RATIO, SAMPLE_PERIOD, wheel_powers

from .vehicle import Pose, Vehicle

MIN_PHYSICS_STEPS = 10
MAX_CORNER_TRAVEL_M = 0.003
TARGET_LAPS = 3


@dataclass(frozen=True)
class Gate:
    axis: int
    at: float
    span: tuple[float, float]
    direction: int

    def crossing(self, before, after):
        old = (before.x, before.y)
        new = (after.x, after.y)
        old_distance = (old[self.axis] - self.at) * self.direction
        new_distance = (new[self.axis] - self.at) * self.direction
        if not old_distance < 0 <= new_distance:
            return None
        fraction = -old_distance / (new_distance - old_distance)
        other = 1 - self.axis
        crossing_position = old[other] + fraction * (new[other] - old[other])
        return fraction if self.span[0] <= crossing_position <= self.span[1] else None


@dataclass(frozen=True)
class Status:
    pose: Pose
    elapsed_s: float
    laps: int
    next_gate: int
    result: str
    contact_part: str | None = None


class TrackSimulator:
    def __init__(self, config):
        self.track_size = tuple(config['track_size_m'])
        self.center = tuple(config['obstacle_center_m'])
        self.obstacle_size = tuple(config['obstacle_size_m'])
        self.offset_limits = tuple(config['obstacle_offset_limit_m'])
        self.start = Pose(*config['start_pose'])
        self.gates = tuple(Gate(**item) for item in config['gates'])
        self.vehicle = Vehicle(**config['vehicle'])
        self.footprints = self.vehicle.footprints()
        self.footprint_radius = max(part.radius for part in self.footprints)
        self.timeout_s = config['timeout_s']

        if any(len(pair) != 2 for pair in (
            self.track_size, self.center, self.obstacle_size, self.offset_limits
        )):
            raise ValueError('Track and obstacle coordinates must be x/y pairs')
        if any(not math.isfinite(value) or value <= 0 for value in (
            *self.track_size, *self.obstacle_size, self.timeout_s
        )):
            raise ValueError('Dimensions and vehicle dynamics must be finite and positive')
        for extent, center, size, limit in zip(
            self.track_size, self.center, self.obstacle_size, self.offset_limits
        ):
            if not math.isfinite(limit) or limit < 0 or not (
                size / 2 + limit < center < extent - size / 2 - limit
            ):
                raise ValueError('The full obstacle movement envelope must fit inside the track')
        if len(self.gates) != 4:
            raise ValueError('Specify three checkpoints followed by the start/finish gate')
        for gate in self.gates:
            if (gate.axis not in (0, 1) or gate.direction not in (-1, 1)
                    or not 0 < gate.at < self.track_size[gate.axis]
                    or len(gate.span) != 2
                    or not 0 <= gate.span[0] < gate.span[1] <= self.track_size[1 - gate.axis]):
                raise ValueError('Invalid gate position, span or direction')
        if any(not math.isfinite(value) for value in vars(self.start).values()):
            raise ValueError('Start pose must be finite')
        if self.collides(self.start, obstacle_center=self.center, obstacle_size=self.envelope_size):
            raise ValueError('The start pose must be clear of walls and the whole obstacle envelope')
        self.reset()

    @property
    def envelope_size(self):
        return tuple(size + 2 * limit for size, limit in zip(self.obstacle_size, self.offset_limits))

    def reset(self, *, seed=None, offset_m=None):
        if offset_m is None:
            rng = random.Random(seed)
            offset_m = tuple(rng.uniform(-limit, limit) for limit in self.offset_limits)
        if len(offset_m) != 2 or any(
            not -limit <= offset <= limit for offset, limit in zip(offset_m, self.offset_limits)
        ):
            raise ValueError('Obstacle offset is outside the configured limits')
        self.obstacle = tuple(center + offset for center, offset in zip(self.center, offset_m))
        self.wheel_speed = (0.0, 0.0, 0.0, 0.0)
        self.status = Status(self.start, 0.0, 0, 0, 'running')
        return self.status

    @property
    def motion(self):
        return self.vehicle.motion(self.wheel_speed)

    def collides(self, pose, *, obstacle_center=None, obstacle_size=None):
        if obstacle_center is None:
            obstacle_center = self.obstacle
        if obstacle_size is None:
            obstacle_size = self.obstacle_size
        return self._contact(pose, obstacle_center, obstacle_size) is not None

    def _contact(self, pose, center, size):
        return next((part.name for part in self.footprints if part.hits(pose, self.track_size, center, size)), None)

    def step(self, command, *, speed=60, inner_ratio=DEFAULT_INNER_RATIO):
        return self.step_motor_powers(*wheel_powers(command, speed, inner_ratio))

    def step_wheels(self, left, right):
        return self.step_motor_powers(left, left, right, right)

    def step_motor_powers(self, left_front, left_rear, right_front, right_rear):
        powers = (left_front, left_rear, right_front, right_rear)
        if any(not -255 <= power <= 255 for power in powers):
            raise ValueError('Wheel commands must be in [-255, 255]')
        pose, elapsed = self.status.pose, self.status.elapsed_s
        laps, gate_index, result = self.status.laps, self.status.next_gate, self.status.result
        if result != 'running':
            raise RuntimeError('Reset the simulator before starting another episode')
        tick = min(SAMPLE_PERIOD, self.timeout_s - elapsed)
        target = tuple(power / 255 * self.vehicle.full_command_speed_m_s for power in powers)
        wheel_speed_bound = max(map(abs, (*self.wheel_speed, *target)))
        corner_speed_bound = wheel_speed_bound * (math.sqrt(2) + self.footprint_radius / self.vehicle.yaw_lever_m)
        steps = max(MIN_PHYSICS_STEPS, math.ceil(tick * corner_speed_bound / MAX_CORNER_TRAVEL_M))
        dt = tick / steps
        alpha = -math.expm1(-dt / self.vehicle.response_time_s)
        contact = None

        for _ in range(steps):
            self.wheel_speed = tuple(
                initial + alpha * (requested - initial)
                for initial, requested in zip(self.wheel_speed, target)
            )
            motion = self.motion
            moved = motion.advance(pose, dt)
            contact = self._contact(moved, self.obstacle, self.obstacle_size)
            if contact is not None:
                elapsed += dt
                result = 'collision'
                break
            crossing = self.gates[gate_index].crossing(pose, moved)
            if crossing is not None:
                gate_index = (gate_index + 1) % len(self.gates)
                if gate_index == 0:
                    laps += 1
                    if laps == TARGET_LAPS:
                        pose = motion.advance(pose, dt * crossing)
                        elapsed += dt * crossing
                        result = 'finished'
                        break
            elapsed += dt
            pose = moved

        if result == 'running' and math.isclose(elapsed, self.timeout_s, rel_tol=0, abs_tol=1e-9):
            elapsed = self.timeout_s
            result = 'timeout'
        self.status = Status(pose, elapsed, laps, gate_index, result, contact)
        return self.status


def demo(sim):
    """Simple waypoint driver for checking the example track and lap counter."""
    width, height = sim.track_size
    margin = 0.5
    points = ((width - margin, margin), (width - margin, height - margin),
              (margin, height - margin), (margin, margin))
    point_index = 0
    path = [sim.status.pose]
    while sim.status.result == 'running':
        pose = sim.status.pose
        x, y = points[point_index]
        if math.hypot(x - pose.x, y - pose.y) < 0.18:
            point_index = (point_index + 1) % len(points)
            x, y = points[point_index]
        error = math.remainder(math.atan2(y - pose.y, x - pose.x) - pose.yaw, math.tau)
        forward = 95 * max(0, math.cos(error)) if abs(error) < 0.85 else 0
        turn = max(-60, min(60, 70 * error))
        path.append(sim.step_wheels(forward - turn, forward + turn).pose)
    return path


def save_plot(sim, path, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    width, height = sim.track_size
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(10, 6), width_ratios=(3, 1), layout='constrained')
    ax.add_patch(Rectangle((0, 0), width, height, fill=False, edgecolor='#142439', linewidth=2))
    for center, size, color, alpha, label in (
        (sim.center, sim.envelope_size, '#6b8097', 0.20, 'Obstacle movement envelope'),
        (sim.obstacle, sim.obstacle_size, '#bd4926', 0.85, 'Obstacle in this run'),
    ):
        lower_left = tuple(coordinate - length / 2 for coordinate, length in zip(center, size))
        ax.add_patch(Rectangle(lower_left, *size, color=color, alpha=alpha, label=label))
    for index, gate in enumerate(sim.gates):
        name = 'Start / Finish' if index == 3 else 'ABC'[index]
        coordinates = ([gate.at, gate.at], gate.span)
        x, y = coordinates if gate.axis == 0 else coordinates[::-1]
        ax.plot(x, y, linestyle='--', color='#87939f', lw=1)
        ax.text(sum(x) / 2 + 0.04, sum(y) / 2 + 0.04, name, fontsize=9)
    ax.plot([pose.x for pose in path], [pose.y for pose in path], color='#157451', label='Demo trajectory')
    for pose in (path[0], path[len(path) // 2], path[-1]):
        for part in sim.footprints:
            color = '#27688f' if part.name == 'body' else '#142439'
            ax.add_patch(Polygon(part.corners(pose), facecolor=color, alpha=0.75))
    ax.set(aspect='equal', xlabel='x (m)', ylabel='y (m)', xlim=(-0.15, width + 0.15), ylim=(-0.15, height + 0.15),
           title=f'Raspbot demo · {sim.status.laps} laps · {sim.status.elapsed_s:.2f} s')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncols=2, frameon=False)
    origin = Pose(0, 0, 0)
    for part in sim.footprints:
        color = '#27688f' if part.name == 'body' else '#142439'
        detail.add_patch(Polygon(part.corners(origin), facecolor=color, alpha=0.85))
        if part.name != 'body':
            name = ''.join(word[0].upper() for word in part.name.split('_'))
            detail.text(part.x, part.y, name, color='white', ha='center', va='center', fontsize=8)
    camera = sim.vehicle.camera_pose(origin)
    detail.plot(camera.x, camera.y, 'o', color='#e86b39')
    detail.annotate('Camera', xy=(camera.x, camera.y), xytext=(8, 10), textcoords='offset points', fontsize=8)
    radius = sim.footprint_radius
    detail.set(aspect='equal', xlabel='Forward (m)', ylabel='Left (m)',
               xlim=(-radius, radius + 0.04), ylim=(-radius, radius), title='Vehicle footprint')
    fig.savefig(output, dpi=160, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('example.json'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--plot', type=Path, help='Save a plan view as a PNG (requires matplotlib)')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    sim = TrackSimulator(config)
    sim.reset(seed=args.seed)
    path = demo(sim)
    print(config.get('geometry_source', 'Geometry source not specified'))
    if config.get('vehicle_source'):
        print(config['vehicle_source'])
    print(f'Obstacle x={sim.obstacle[0]:.3f} m, y={sim.obstacle[1]:.3f} m')
    print(f'{sim.status.result}: {sim.status.laps}/{TARGET_LAPS} laps in {sim.status.elapsed_s:.3f} s')
    if sim.status.contact_part:
        print(f'First contact: {sim.status.contact_part}')
    if args.plot:
        save_plot(sim, path, args.plot)
    return 0 if sim.status.result == 'finished' else 1


if __name__ == '__main__':
    raise SystemExit(main())
