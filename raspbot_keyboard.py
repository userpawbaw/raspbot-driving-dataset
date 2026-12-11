import argparse
import socket
import time
import tkinter as tk
from uuid import uuid4

from raspbot_autonomy import KEEP, RUNNING, START, STOP, STOPPED, run_token
from raspbot_recording import MODE_NAMES, capture_packet, recording_packet

PORT = 5005
KEYS = {'w': 'w', 's': 's', 'a': 'a', 'd': 'd',
        'up': 'w', 'down': 's', 'left': 'a', 'right': 'd'}


def command_for(pressed, arcs=False):
    if not pressed:
        return b'STOP'
    if arcs:
        directions = [KEYS[key] for key in reversed(pressed)]
        motion = next((key for key in directions if key in 'ws'), '')
        turn = next((key for key in directions if key in 'ad'), '')
        return (motion + turn).upper().encode('ascii')
    return KEYS[next(reversed(pressed))].upper().encode('ascii')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('robot_ip')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--record', action='store_true', help='Enable recording controls')
    modes.add_argument('--auto', action='store_true', help='Toggle ONNX driving with Space or the button')
    parser.add_argument('--arcs', action='store_true',
                        help='Combine forward/reverse and turn keys into arc commands')
    parser.add_argument('--capture-controls', action='store_true',
                        help='With --record, enable B for a new take and Q/E for speed')
    args = parser.parse_args()
    if args.auto and args.arcs:
        parser.error('--arcs is for manual driving')
    if args.capture_controls and not args.record:
        parser.error('--capture-controls requires --record')

    window = tk.Tk()
    window.title('Raspbot keyboard test')
    x11 = window.tk.call('tk', 'windowingsystem') == 'x11'
    instructions = ('Space starts or stops ONNX driving.' if args.auto else
                    'Use WASD or arrow keys. Last pressed direction wins. Space stops.')
    if args.arcs:
        instructions = 'Use WASD or arrow keys. W/S + A/D drives an arc. Space stops.'
    tk.Label(window, text=instructions, padx=20, pady=20).pack()
    intent = tk.StringVar(value='ONNX driving stopped' if args.auto else 'Sent: STOP')
    tk.Label(window, textvariable=intent).pack()
    status = tk.StringVar(value='Waiting for robot reply')
    tk.Label(window, textvariable=status, padx=20, pady=15).pack()

    recording_status = tk.StringVar()
    if args.record:
        tk.Label(window, text='R: recording on/off    M: normal/recovery').pack()
        tk.Label(window, textvariable=recording_status, padx=20, pady=10).pack()
    capture_status = tk.StringVar(value='Waiting for receiver speed')
    if args.capture_controls:
        tk.Label(window, text='B: mark new take while stopped    Q / E: speed -5 / +5').pack()
        tk.Label(window, textvariable=capture_status, padx=20, pady=10).pack()

    enabled = False
    mode = 0
    revision = 0
    controls_held = set()
    control_releases = {}
    pressed = {}  # Insertion order follows physical key presses.
    movement_releases = {}
    blocked = set()
    latest_ack = b''
    last_reply = float('-inf')
    auto_token = None
    capture_token = uuid4().hex[:16].encode('ascii')
    speed = 0  # Ask the receiver for its starting setting.
    marker = 0
    marker_ack = (0, 'idle')
    take_ack = 0
    confirmed_revision = -1

    def marker_busy():
        return args.capture_controls and (marker > marker_ack[0] or marker_ack[1] == 'marking')

    def manual_packet(command, packet_revision, packet_enabled):
        if args.capture_controls:
            return capture_packet(capture_token, packet_revision, packet_enabled, mode, speed, marker, command)
        if args.record:
            return recording_packet(command, packet_revision, packet_enabled, mode)
        return command

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
        client.connect((args.robot_ip, PORT))
        client.setblocking(False)

        def set_recording(new_enabled, new_mode):
            nonlocal enabled, mode, revision
            if (enabled, mode) != (new_enabled, new_mode):
                revision += 1
                enabled, mode = new_enabled, new_mode

        def send(command):
            intent.set('Sent: ' + command.decode())
            try:
                client.send(manual_packet(command, revision, enabled))
            except OSError:
                pass

        def send_auto(packet):
            try:
                client.send(packet)
            except OSError:
                pass

        def command():
            return command_for(pressed, arcs=args.arcs)

        def stop(event=None):
            nonlocal auto_token
            if args.auto:
                send_auto(STOP + auto_token if auto_token is not None else b'STOP')
                auto_token = None
                auto_button.configure(text='Start')
                intent.set('ONNX driving stopped')
                return
            set_recording(False, mode)
            blocked.update(pressed)
            pressed.clear()
            send(b'STOP')

        def toggle_auto():
            nonlocal auto_token
            if auto_token is not None:
                stop()
            elif time.monotonic() - last_reply <= 0.5:
                auto_token = run_token()
                auto_button.configure(text='Stop')
                intent.set('Waiting for ONNX start confirmation')
                send_auto(START + auto_token)

        if args.auto:
            auto_button = tk.Button(window, text='Start', command=toggle_auto, takefocus=False)
            auto_button.pack(pady=(0, 15))

        def on_press(event):
            nonlocal marker, revision, speed
            key = event.keysym.lower()
            if args.auto and key == 'space':
                if key in control_releases:
                    window.after_cancel(control_releases.pop(key))
                if key not in controls_held:
                    controls_held.add(key)
                    toggle_auto()
                return 'break'
            if args.auto:
                return
            if key == 'space':
                stop()
            elif (args.record and key in ('r', 'm')) or (args.capture_controls and key in ('b', 'q', 'e')):
                if key in control_releases:
                    window.after_cancel(control_releases.pop(key))
                if key not in controls_held:
                    controls_held.add(key)
                    connected = time.monotonic() - last_reply <= 0.5
                    if key == 'r' and connected:
                        set_recording(not enabled, mode)
                    elif key == 'm':
                        set_recording(enabled, 1 - mode)
                    elif key == 'b' and connected and not pressed and not marker_busy():
                        set_recording(True, mode)
                        marker += 1
                        revision += 1
                    elif key in ('q', 'e') and connected and speed and not marker_busy():
                        speed = max(1, min(255, speed + (5 if key == 'e' else -5)))
                        revision += 1
                    send(command())
            elif key in KEYS and not marker_busy():
                pending = movement_releases.pop(key, None)
                if pending is not None:
                    timer, released_at = pending
                    window.after_cancel(timer)
                    if released_at == event.time:
                        return
                    blocked.discard(key)
                    pressed.pop(key, None)
                if key not in pressed and key not in blocked:
                    pressed[key] = None
                    send(command())

        def release_control(key):
            controls_held.discard(key)
            control_releases.pop(key, None)

        def on_release(event):
            key = event.keysym.lower()
            if key in controls_held and key not in control_releases:
                # X11 can emit a release/press pair on key repeat.
                control_releases[key] = window.after(60, release_control, key)
            if key not in pressed and key not in blocked:
                return
            if x11:
                # X11 repeat can synthesize a release and press at the same timestamp.
                if key not in movement_releases:
                    timer = window.after(10, release_movement, key)
                    movement_releases[key] = (timer, event.time)
            else:
                release_movement(key)

        def release_movement(key):
            movement_releases.pop(key, None)
            blocked.discard(key)
            if key in pressed:
                del pressed[key]
                send(command())

        def update():
            nonlocal latest_ack, last_reply, marker_ack, confirmed_revision, speed, take_ack
            for _ in range(32):
                try:
                    reply = client.recv(128)
                    if args.capture_controls:
                        fields = reply.split(b':')
                        if len(fields) != 7 or fields[:2] != [b'ACK2', capture_token]:
                            continue
                        try:
                            ack_revision, actual_speed, ack_marker, take = map(int, fields[2:6])
                            marker_state = fields[6].decode('ascii')
                        except (ValueError, UnicodeError):
                            continue
                        if ack_revision >= confirmed_revision:
                            confirmed_revision = ack_revision
                            if ack_revision >= revision:
                                speed = actual_speed
                            # A delayed marking ACK must not replace a completion ACK.
                            if ack_marker > marker_ack[0] or (
                                ack_marker == marker_ack[0] and marker_ack[1] in ('idle', 'marking')
                            ):
                                marker_ack = (ack_marker, marker_state)
                                take_ack = take
                    latest_ack = reply
                    last_reply = time.monotonic()
                    if auto_token is not None:
                        if latest_ack == STOPPED + auto_token:
                            stop()
                        elif latest_ack == RUNNING + auto_token:
                            intent.set('ONNX driving active')
                except OSError:
                    break
            if time.monotonic() - last_reply > 0.5:
                stop()
                status.set('No reply from Raspbot')
            elif args.auto:
                status.set('Connected to Raspbot')
            elif not args.capture_controls:
                status.set('Raspbot received: ' + latest_ack.decode('ascii', errors='replace'))
            else:
                status.set('Connected to Raspbot')
            if args.record:
                expected = recording_packet(command(), revision, enabled, mode).rsplit(b':', 1)[0]
                confirmed = time.monotonic() - last_reply <= 0.5 and latest_ack.startswith(expected + b':')
                if args.capture_controls:
                    confirmed = time.monotonic() - last_reply <= 0.5 and confirmed_revision >= revision
                    marker_text = ('Marking: wait before moving' if marker_busy() else marker_ack[1])
                    capture_status.set(f'Speed {speed or "—"} | Recorded take {take_ack}: {marker_text}')
                label = MODE_NAMES[mode]
                state = 'ON' if enabled else 'OFF'
                recording_status.set(f'Recording {state} | {label} | ' + ('confirmed' if confirmed else 'waiting for receiver'))
            if args.auto:
                send_auto(KEEP + auto_token if auto_token is not None else b'STOP')
            else:
                send(command())
            window.after(100, update)

        window.bind('<KeyPress>', on_press)
        window.bind('<KeyRelease>', on_release)
        window.bind('<FocusOut>', stop)
        def on_focus(event):
            if args.auto:
                return
            blocked.clear()
            for timer, _ in movement_releases.values():
                window.after_cancel(timer)
            movement_releases.clear()
            controls_held.clear()
            for pending in control_releases.values():
                window.after_cancel(pending)
            control_releases.clear()

        window.bind('<FocusIn>', on_focus)
        window.bind('<Escape>', lambda event: window.destroy())
        window.focus_set()
        try:
            update()
            window.mainloop()
        finally:
            try:
                if args.auto and auto_token is not None:
                    packet = STOP + auto_token
                else:
                    packet = manual_packet(b'STOP', revision + 1, False)
                client.send(packet)
            except OSError:
                pass


if __name__ == '__main__':
    main()
