import json
import unittest

from mlpiano.rules import (DEFAULT_CONFIG, Evidence, KeyMachine, RuleDetector,
                           compare_events, KeyEvent, match_edges, surface_evidence)


CONFIG=json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def row(value):
    return dict(reliable=True,delta_mm=value,noise_mm=.7,visible_fraction=.75,
                front_left_delta_mm=value,front_left_visible_fraction=.8,
                rear_delta_mm=value,rear_visible_fraction=.7)


class RuleTests(unittest.TestCase):
    def test_chord_and_repeat(self):
        rule=RuleDetector(["C4","D4"],CONFIG)
        values=[(0,0),(7,7),(6,6),(7,0),(6,0),(0,7),(0,7),(7,6),(7,6)]
        out=[(e.key_id,e.event_type) for i,(c,d) in enumerate(values)
             for e in rule.update(i*.04,{"C4":row(c),"D4":row(d)})]
        self.assertEqual(out,[("C4","KEY_DOWN"),("D4","KEY_DOWN"),("D4","KEY_UP"),
                              ("C4","KEY_UP"),("D4","KEY_DOWN"),("C4","KEY_DOWN")])

    def test_corrupt_visibility_and_single_patch_do_not_vote(self):
        sample=row(7)
        sample.update(rear_delta_mm=None,finger_delta_mm=100)
        self.assertEqual(surface_evidence(sample,CONFIG).state,"unknown")
        self.assertEqual(surface_evidence(dict(row(8),visible_fraction=.03),CONFIG).state,"unknown")
        self.assertEqual(surface_evidence(dict(row(3.6),noise_mm=2),CONFIG).state,"neutral")

    def test_brief_and_expired_occlusion_have_distinct_outcomes(self):
        key=KeyMachine("C4",CONFIG)
        values=[(0,"down"),(.04,"down"),(.08,"unknown"),(.13,"down"),
                (.16,"unknown"),(.52,"unknown"),(.55,"down"),(.58,"down"),
                (.62,"up"),(.66,"up"),(.70,"down"),(.74,"down"),
                (.8,"up"),(.84,"up")]
        events=[(e.event_type,round(e.timestamp_s,2)) for t,s in values
                for e in key.update(t,Evidence(s,.8))]
        self.assertEqual(events,[("KEY_DOWN",.04),("CANCEL",.52),
                                 ("KEY_DOWN",.74),("KEY_UP",.84)])
        self.assertEqual(key.state,"RELEASED")

    def test_capture_gap_does_not_confirm_pending_edge(self):
        key=KeyMachine("C4",CONFIG)
        self.assertFalse(key.update(0.,Evidence("down",1)))
        self.assertFalse(key.update(.20,Evidence("down",1)))
        self.assertEqual(key.update(.24,Evidence("down",1))[0].first_evidence_s,.20)

    def test_event_matching_preserves_note_and_edge_and_counts_extra(self):
        self.assertEqual(match_edges([.04,.11],[0,.06],.075),[(0,0),(1,1)])
        pred=[KeyEvent(n,k,t,1.,t) for n,k,t in [
            ("C4","KEY_DOWN",.09),("C4","KEY_DOWN",.11),("C4","CANCEL",.40),("D4","KEY_DOWN",.55)]]
        truth=[dict(kind=k,note=p,timestamp_s=t) for p,k,t in [
            (60,"KEY_DOWN",.1),(60,"KEY_UP",.42),(60,"KEY_DOWN",.55)]]
        result=compare_events(pred,truth,{"C4":60,"D4":62},.15)
        self.assertEqual((result["KEY_DOWN"]["matched"],result["KEY_DOWN"]["extra"],
                          result["KEY_DOWN"]["missed"]),(1,2,1))
        self.assertEqual(result["KEY_UP"]["missed"],1)
        self.assertEqual(result["KEY_UP"]["extra"],0)


if __name__=="__main__":
    unittest.main()
