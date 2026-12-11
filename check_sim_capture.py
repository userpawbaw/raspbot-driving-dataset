"""Verify that a simulator capture can be decoded and joined by sample and time."""

import argparse
import csv
import json
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

from raspbot_receiver import ACTION_NAMES, wheel_powers
from raspbot_recording import MOTOR_POWER_COLUMNS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def decoded_frames(path):
    video = cv2.VideoCapture(str(path))
    try:
        require(video.isOpened(), f'Cannot open video {path}')
        count = 0
        while video.read()[0]:
            count += 1
        require(count > 0, f'No frames in {path}')
        return count
    finally:
        video.release()


def check_motor_settings(commands, events, session):
    recording = session['recording']
    speed_limit = session['capture_settings']['max_speed']
    changes = [row for row in events if row['event'] == 'speed_set']
    change_times = [float(row['command_clock_s']) for row in changes]
    require(np.isfinite(change_times).all() and change_times == sorted(change_times),
            'Invalid speed change timestamps')
    speeds = [int(recording['speed'])] + [int(row['speed']) for row in changes]
    require(all(1 <= speed <= speed_limit <= 255 for speed in speeds), 'Speed outside configured limits')
    for row, speed in zip(changes, speeds[1:]):
        require(min(int(row['requested_speed']), speed_limit) == speed, 'Requested speed does not match settings')
    for row in commands:
        index = bisect_right(change_times, float(row['issued_s']))
        speed = int(row['speed'])
        expected = wheel_powers(row['command'].encode('ascii'), speed, float(recording['inner_ratio']))
        require(speed == speeds[index] and expected == tuple(int(row[key]) for key in MOTOR_POWER_COLUMNS),
                f'Motor command or speed mismatch at {row["issued_s"]} s')
    print(f'OK: {len(changes)} speed changes and four motor commands checked against session settings')


def check(directory):
    session = json.loads((directory / 'session.json').read_text(encoding='utf-8'))
    log_version = session.get('log_schema_version', 1)
    require(session['video_complete'] and session['dropped_video_samples'] == 0,
            'Receiver reported missing video frames')
    recording = session['recording']
    require(session['datasets'], 'Session has no NPZ files')
    require(np.isfinite(float(session['sample_zero_in_commands_s'])), 'Invalid command clock offset')

    rows = csv_rows(directory / 'drive.csv')
    frames = decoded_frames(directory / 'front.avi')
    require(frames == len(rows), f'AVI has {frames} frames, CSV has {len(rows)} rows')
    require([int(row['video_frame']) for row in rows] == list(range(frames)), 'Unexpected gaps in video_frame')
    samples = [row for row in rows if row.get('record_type', 'sample') == 'sample']
    cues = [row for row in rows if row.get('record_type') == 'sync']
    require(samples and len(samples) + len(cues) == frames, 'Invalid frame record types or missing samples')
    require([int(row['sample_index']) for row in samples] == list(range(len(samples))),
            'Unexpected gaps in sample_index')
    require(all(not row['sample_index'] for row in cues), 'Tilt frames cannot be labeled as training samples')
    if log_version >= 2 or 'session_start_utc' in session:
        utc = [row['capture_utc'] for row in rows]
        require(all(first <= second for first, second in zip(utc, utc[1:])) and all(utc),
                'Missing or out-of-order frame UTC timestamps')
        events = csv_rows(directory / 'events.csv')
        cue_ids = {int(row['take_id']) for row in cues}
        ready = [int(row['take_id']) for row in events if row['event'] == 'take_ready']
        for take_id in ready:
            tilts = [int(row['tilt']) for row in events
                     if row['event'] == 'tilt' and int(row['take_id']) == take_id]
            expected = [session['sync_tilt'], recording['tilt']] * 2
            require(tilts == expected and take_id in cue_ids, f'Take {take_id} has an incomplete tilt cue')
        print(f'Session UTC {session["session_start_utc"]} | completed takes: {ready}')

    capture_times = [float(row['capture_s']) for row in samples]
    sample_times = [float(row['sample_s']) for row in samples]
    actions = [ACTION_NAMES[row['command'].encode('ascii')] for row in samples]
    for dataset in session['datasets']:
        with np.load(directory / dataset) as data:
            require(np.array_equal(data['frame_timestamps'][:, -1], capture_times),
                    f'Frame timestamps differ from {dataset}')
            require(np.array_equal(data['timestamps'], sample_times), f'Sample timestamps differ from {dataset}')
            names = data['action_names'].tolist()
            require([names[index] for index in data['actions']] == actions, f'Action rows differ from {dataset}')

    commands = csv_rows(directory / 'commands.csv')
    require(commands and commands[0]['command'] == commands[-1]['command'] == 'STOP',
            'Motor log must start and end with STOP')
    issued = np.array([float(row['issued_s']) for row in commands])
    returned = np.array([float(row['returned_s']) for row in commands])
    require(np.isfinite(issued).all() and np.isfinite(returned).all()
            and np.all(issued <= returned) and np.all(returned[:-1] <= issued[1:]),
            'Invalid motor command timestamps')
    first_sample = sample_times[0] + session['sample_zero_in_commands_s']
    last_sample = sample_times[-1] + session['sample_zero_in_commands_s']
    require(issued[0] <= first_sample <= last_sample <= returned[-1],
            'Motor log does not cover the sample interval')
    if log_version >= 2:
        check_motor_settings(commands, events, session)
    extra_video = session.get('video_20hz')
    if extra_video:
        require(extra_video['dropped_frames'] == 0, '20 Hz video writer dropped frames')
        extra_rows = csv_rows(directory / extra_video['log'])
        extra_count = decoded_frames(directory / extra_video['video'])
        require(extra_count == len(extra_rows) == extra_video['frames'], '20 Hz video/log frame count mismatch')
        slots = [int(row['slot']) for row in extra_rows]
        times = [float(row['command_clock_s']) for row in extra_rows]
        require(np.isfinite(times).all() and all(first < second for first, second in zip(times, times[1:])),
                'Invalid 20 Hz video timestamps')
        require([int(row['video_frame']) for row in extra_rows] == list(range(extra_count))
                and slots == [int(stamp * 20) for stamp in times] and len(set(slots)) == extra_count,
                'Invalid 20 Hz frame indices')
        print(f'OK: {extra_count} frames in the separate 20 Hz video')
    print(f'OK: {frames} front frames ({len(cues)} tilt), {len(commands)} motor commands, '
          f'{len(session["datasets"])} NPZ files')
    print(f'Tilt home={recording["tilt"]}, initial motor speed={recording["speed"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, help='Receiver --drive-video directory')
    parser.add_argument('--overhead', type=Path, help='Optional external overhead video')
    args = parser.parse_args()
    try:
        check(args.capture)
        if args.overhead:
            count = decoded_frames(args.overhead)
            print(f'OK: {count} overhead frames. Verify the double tilt at each take visually.')
    except (OSError, ValueError, TypeError, KeyError, IndexError, cv2.error) as error:
        parser.exit(1, f'Capture check failed: {error}\n')


if __name__ == '__main__':
    main()
