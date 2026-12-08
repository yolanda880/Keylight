import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mlpiano.measurement_trace import LowKeyTrace, _write_json


class MeasurementTraceTests(unittest.TestCase):
    def test_temporary_status_sharing_error_does_not_interrupt_frames_or_leave_stale_state(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'runs/test').mkdir(parents=True)
            released, saved = threading.Event(), threading.Event()
            def write_when_free(path, mark):
                if not released.is_set():
                    raise PermissionError(13, 'sharing violation')
                _write_json(path, mark)
                saved.set()
            with patch('mlpiano.measurement_trace._write_json', side_effect=write_when_free):
                with LowKeyTrace(root, 'test', 'synthetic') as trace:
                    trace.request.write_text('test-lock')
                    for stamp in (1., 2., 13.):
                        trace.frame(stamp, [], [], {}, [], 'test')
                    self.assertFalse(trace.status.exists())
                released.set()
                self.assertTrue(saved.wait(2))
            mark = json.loads(trace.status.read_text())
            self.assertEqual((mark['state'], mark['frames']), ('finished', 3))
            self.assertEqual(len((root/mark['trace']).read_text().splitlines()), 4)

    def test_trace_write_error_is_reported_without_disrupting_camera(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'runs/test').mkdir(parents=True)
            with LowKeyTrace(root, 'test', 'synthetic') as trace:
                trace.request.write_text('test-stream')
                trace.frame(1., [], [], {}, [], 'test')
                trace.stream = Mock(wraps=trace.stream)
                trace.stream.write.side_effect = OSError('test disk write failure')
                trace.frame(2., [], [], {}, [], 'test')
                self.assertIsNone(trace.stream)
                self.assertEqual(json.loads(trace.status.read_text())['state'], 'error')
                trace.frame(3., [], [], {}, [], 'test')

    def test_armed_capture_waits_for_named_down_and_keeps_pre_roll(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'runs/test').mkdir(parents=True)
            keys = [SimpleNamespace(note=n, midi=m, key_type='white') for n,m in [('D3',50),('E3',52)]]
            features = {k.note: {} for k in keys}
            with LowKeyTrace(root, 'test', 'synthetic') as trace:
                trace.request.write_text('{"id":"single-d3","start_on":"D3"}')
                for stamp, note, kind in [(1.,'E3','KEY_DOWN'),(20.,'D3','KEY_UP'),(20.3,'E3','KEY_DOWN')]:
                    trace.frame(stamp, keys, [], features, [dict(key_id=note,event_type=kind,timestamp_s=stamp)], 'test')
                    self.assertEqual(json.loads(trace.status.read_text())['state'], 'armed')
                trace.frame(20.5, keys, [], features, [dict(key_id='D3',event_type='KEY_DOWN',timestamp_s=20.48)], 'test')
                mark = json.loads(trace.status.read_text())
                self.assertEqual((mark['state'],mark['start_s'],mark['trigger_s'],mark['pre_roll_frames']),
                                 ('recording',20.5,20.48,2))
                trace.frame(32.5, keys, [], features, [], 'test')
                done = json.loads(trace.status.read_text())
                self.assertEqual((done['state'],done['frames']), ('finished',4))
                rows = [json.loads(l) for l in (root/done['trace']).read_text().splitlines()[1:]]
                self.assertEqual([r['timestamp_s'] for r in rows], [20.,20.3,20.5,32.5])
                trace.request.write_text('{"id":"no-strike","start_on":"D3"}')
                trace.frame(40., keys, [], features, [], 'test')
                trace.frame(40.+trace.arm_timeout, keys, [], features, [], 'test')
                self.assertEqual(json.loads(trace.status.read_text())['state'], 'timed_out')

    def test_requests_only_and_records_exact_observations_until_finished(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'runs'/'test').mkdir(parents=True)
            keys = [SimpleNamespace(key_type='white', midi=m, note=f'W{n}')
                    for n, m in enumerate((50,52,53,55,57,59,60,62,64,65))]
            features = {k.note: {'delta_mm': 3.25, 'local_part_delta_mm': 3., 'rear_delta_mm': None} for k in keys}
            contact = [{'key_id': 'W1', 'event_type': 'KEY_DOWN', 'timestamp_s': 1.49}]
            with LowKeyTrace(root, 'test', 'synthetic') as trace:
                trace.frame(1., keys, [], features, [], 'context_rule')
                self.assertFalse(trace.status.exists())
                trace.request.write_text('low-42')
                trace.frame(1.2, keys, [], features, [], 'context_rule')
                self.assertTrue(trace.request.exists())
                trace.frame(1.5, keys, [{}], features, contact, 'context_rule')
                mark = json.loads(trace.status.read_text())
                self.assertEqual((mark['state'], mark['request_id'], mark['run_id']), ('recording', 'low-42', 'test'))
                self.assertFalse(trace.request.exists())
                trace.frame(13.51, keys, [], features, [], 'context_rule')
                done = json.loads(trace.status.read_text())
                self.assertEqual((done['state'],done['frames'],done['edges']), ('finished',2,1))
                header, first, last = [json.loads(line) for line in (root/mark['trace']).read_text().splitlines()]
                self.assertEqual(header['source'], 'synthetic')
                self.assertEqual(first['features'], {k.note: features[k.note] for k in keys[:9]})
                self.assertEqual((first['hand_count'],first['events'],last['timestamp_s']), (1,contact,13.51))
                trace.request.write_text('another')
                trace.frame(14., keys, [], features, [], 'context_rule')
            self.assertEqual(json.loads(trace.status.read_text())['state'], 'interrupted')
