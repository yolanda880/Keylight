"""Short, explicitly requested traces of the low register in the running game."""
import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from .game_bridge import _write_json


class _TraceStatus:
    """Keep the newest status across realignments if a Windows reader holds the file."""
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.pending = self.worker = None

    def _flush(self):
        try:
            _write_json(self.path, self.pending)
        except OSError:
            return
        self.pending = None

    def publish(self, mark):
        with self.lock:
            self.pending = dict(mark)
            self._flush()
            if self.pending is not None and self.worker is None:
                self.worker = threading.Thread(target=self._retry, name='low-trace-status', daemon=True)
                self.worker.start()

    def _retry(self):
        while True:
            time.sleep(.25)
            with self.lock:
                if self.pending is not None:
                    self._flush()
                if self.pending is None:
                    self.worker = None
                    return


@lru_cache(maxsize=8)
def _status_for(path):
    return _TraceStatus(path)


class LowKeyTrace:
    duration = 12.
    arm_timeout = 180.

    def __init__(self, output, run_id, source):
        self.output = Path(output)
        self.run_id, self.source = run_id, source
        self.request = self.output / 'measure-low.request'
        self.status = self.output / 'measure-low-status.json'
        self.publisher = _status_for(self.status)
        self.stream = None
        self.next_check = 0.

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.stream is not None:
            self.finish('interrupted')

    def finish(self, state, error=None):
        if self.stream is not None:
            try:
                self.stream.close()
            except OSError as exc:
                state, error = 'error', str(exc)
            self.stream = None
        self.mark.update(state=state, frames=self.frames, edges=self.edges, last_s=self.last_s)
        if error:
            self.mark['error'] = error
        self.publisher.publish(self.mark)

    def frame(self, stamp, keys, hands, features, events, detector):
        if self.stream is None:
            if stamp < self.next_check:
                return
            self.next_check = stamp + .5
            try:
                data = self.request.read_bytes()
                self.request.unlink()
            except OSError:
                return
            encoding = 'utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
            requested = data.decode(encoding, errors='replace').strip()
            token = uuid4().hex[:12]
            path = Path('runs') / self.run_id / f'low-check-{token}.jsonl'
            white = sorted((k for k in keys if k.key_type == 'white'), key=lambda k: k.midi)
            # One white octave, plus its next two higher neighbours for competition checks.
            self.notes = {k.note: int(k.midi) for k in white[:9]}
            start_on = None
            if requested.startswith('{'):
                try:
                    options = json.loads(requested)
                    requested = str(options.get('id') or token)
                    start_on = str(options.get('start_on') or '').strip().upper() or None
                except ValueError:
                    pass
            self.frames = self.edges = 0
            self.start_s = None if start_on is not None else stamp
            self.last_s = stamp
            self.pre_roll = deque(maxlen=30)
            requested_at = datetime.now(timezone.utc).isoformat()
            self.mark = dict(state='armed' if start_on else 'recording', request_id=requested or token, run_id=self.run_id,
                             trace=path.as_posix(), source=self.source, detector=detector,
                             start_s=self.start_s, start_on=start_on, arm_s=stamp, arm_timeout_s=self.arm_timeout,
                             duration_s=self.duration, requested_at=requested_at, started_at=None if start_on else requested_at,
                             notes=self.notes)
            if start_on and start_on not in self.notes:
                self.finish('error', f'{start_on} is outside the measured low keys.')
                return
            try:
                self.stream = (self.output/path).open('x', encoding='utf-8', buffering=65536)
                self.stream.write(json.dumps(dict(type='header', **self.mark))+'\n')
            except (OSError, TypeError, ValueError) as exc:
                self.finish('error', str(exc))
                return
            self.publisher.publish(self.mark)
        try:
            row = dict(type='frame', timestamp_s=stamp, hand_count=len(hands),
                       features={name: features[name] for name in self.notes}, events=events)
            if self.start_s is None:
                trigger = next((e for e in events if e['key_id'] == self.mark['start_on']
                                and e['event_type'] == 'KEY_DOWN'), None)
                if trigger is not None:
                    row['trigger_s'] = trigger['timestamp_s']
            line = json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n'
            if self.start_s is None:
                self.pre_roll.append((stamp, line, len(events)))
                while self.pre_roll[0][0] < stamp - .6:
                    self.pre_roll.popleft()
                if trigger is None and stamp-self.mark['arm_s'] < self.arm_timeout:
                    return
                for _, buffered, count in self.pre_roll:
                    self.stream.write(buffered)
                    self.frames += 1
                    self.edges += count
                self.last_s = stamp
                if trigger is None:
                    self.finish('timed_out')
                    return
                self.start_s = stamp
                self.mark.update(state='recording', start_s=stamp, trigger_s=trigger['timestamp_s'],
                                 pre_roll_frames=self.frames-1, started_at=datetime.now(timezone.utc).isoformat())
                self.publisher.publish(self.mark)
                return
            self.stream.write(line)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.finish('error', str(exc))
            return
        self.last_s = stamp
        self.frames += 1
        self.edges += len(events)
        if stamp - self.start_s >= self.duration:
            self.finish('finished')
