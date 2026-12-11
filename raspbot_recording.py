"""Shared recording labels and keyboard/receiver packet format."""

import csv
import time
from datetime import datetime, timezone
from queue import Empty, Full, Queue
from threading import Event, Thread

MODE_NAMES = ('NORMAL', 'RECOVERY')
MOTOR_POWER_COLUMNS = ('left1', 'left2', 'right1', 'right2')
DRIVE_VIDEO_COLUMNS = ('sample_index', 'capture_s', 'sample_s', 'command', 'mode', 'segment_id',
                       *MOTOR_POWER_COLUMNS, 'capture_utc', 'take_id', 'speed', 'record_type')


def recording_packet(command, revision, enabled, mode):
    label = MODE_NAMES[mode] if enabled else 'OFF'
    return b'REC:%d:%s:%s' % (revision, label.encode('ascii'), command)


def parse_recording_packet(packet):
    if not packet or not packet.startswith(b'REC:'):
        return None
    try:
        _, revision, label, command = packet.split(b':')
        revision = int(revision)
        label = label.decode('ascii')
        mode = None if label == 'OFF' else MODE_NAMES.index(label)
    except (ValueError, UnicodeError):
        return None
    return (command, revision, mode) if revision >= 0 else None


def capture_packet(token, revision, enabled, mode, speed, marker, command):
    label = MODE_NAMES[mode].encode('ascii') if enabled else b'OFF'
    return b'REC2:%s:%d:%s:%d:%d:%s' % (token, revision, label, speed, marker, command)


def parse_capture_packet(packet):
    if not packet or not packet.startswith(b'REC2:'):
        return None
    try:
        _, token, revision, label, speed, marker, command = packet.split(b':')
        revision, speed, marker = int(revision), int(speed), int(marker)
        mode = None if label == b'OFF' else MODE_NAMES.index(label.decode('ascii'))
    except (ValueError, UnicodeError):
        return None
    if len(token) == 16 and revision >= 0 and 0 <= speed <= 255 and marker >= 0:
        return token, revision, mode, speed, marker, command
    return None


class TiltCue:
    """Emit two tilt excursions without blocking the receiver's STOP handling."""

    def __init__(self, home, alternate):
        self.home = home
        self.angles = (alternate, home, alternate, home)
        self.index = len(self.angles)
        self.deadline = None
        self.settled_after = None

    @property
    def running(self):
        return self.deadline is not None

    def start(self, now):
        self.index = 0
        self.deadline = now + 0.4  # Record the stationary view before moving the camera.
        self.settled_after = None

    def advance(self, now, move, oldest_frame):
        if not self.running or now < self.deadline:
            return False
        if self.index == len(self.angles):
            if oldest_frame < self.settled_after:
                return False
            self.deadline = None
            return True
        move(self.angles[self.index])
        self.index += 1
        moved_at = time.monotonic()
        self.deadline = moved_at + 0.4
        if self.index == len(self.angles):
            self.settled_after = moved_at + 0.25
        return False

    def cancel(self, move):
        if self.running:
            self.deadline = None
            move(self.home)


class MotorCommandLog:
    def __init__(self, path):
        self.origin = time.monotonic()
        self.unix_origin = time.time()
        self.file = path.open('x', newline='', encoding='utf-8')
        self.rows = csv.writer(self.file)
        self.rows.writerow(('issued_s', 'returned_s', 'command', *MOTOR_POWER_COLUMNS,
                            'speed', 'take_id', 'mode'))

    def utc(self, monotonic_time):
        unix_time = self.unix_origin + (monotonic_time - self.origin)
        return datetime.fromtimestamp(unix_time, tz=timezone.utc).isoformat(timespec='milliseconds')

    def append(self, issued, returned, command, powers, *, speed, take_id, mode):
        self.rows.writerow((issued - self.origin, returned - self.origin,
                            command.decode('ascii'), *powers, speed, take_id, mode))

    def close(self):
        self.file.close()


class DrivingVideo:
    """Write camera frames and the matching dataset sample log off the control loop."""

    def __init__(self, cv2, directory, fps, *, stem='front', log_name='drive', columns=DRIVE_VIDEO_COLUMNS):
        self.cv2 = cv2
        self.directory = directory
        self.fps = fps
        self.stem = stem
        self.log_name = log_name
        self.columns = columns
        self.frames_written = 0
        self.pending = Queue(maxsize=8)
        self.closing = Event()
        self.error = None
        self.dropped = 0
        self.thread = Thread(target=self.write, daemon=True)

    def submit(self, frame, row):
        try:
            self.pending.put_nowait((frame, row))
        except Full:
            self.dropped += 1
            if self.dropped == 1:
                print(f'{self.stem}.avi writer is falling behind. Some frames may be missing.', flush=True)

    def write(self):
        video = None
        try:
            with (self.directory / f'{self.log_name}.csv').open('w', newline='', encoding='utf-8') as file:
                log = csv.writer(file)
                log.writerow(('video_frame', *self.columns))
                frame_index = 0
                while not self.closing.is_set() or not self.pending.empty():
                    try:
                        frame, row = self.pending.get(timeout=0.1)
                    except Empty:
                        continue
                    height, width = frame.shape[:2]
                    if video is None:
                        size = (width, height)
                        video = self.cv2.VideoWriter(str(self.directory / f'{self.stem}.avi'),
                                                     self.cv2.VideoWriter_fourcc(*'MJPG'),
                                                     self.fps, size)
                        if not video.isOpened():
                            raise RuntimeError('Cannot open the MJPEG video writer')
                    if (width, height) != size:
                        raise RuntimeError('Camera resolution changed during recording')
                    video.write(frame)
                    log.writerow((frame_index, *row))
                    frame_index += 1
                    self.frames_written = frame_index
        except Exception as error:
            self.error = error
        finally:
            if video is not None:
                video.release()

    def close(self):
        self.closing.set()
        if self.thread.ident is not None:
            self.thread.join()
        if self.dropped:
            print(f'Video samples dropped: {self.dropped}', flush=True)
        if self.error is not None:
            raise RuntimeError('Driving video recording failed') from self.error
