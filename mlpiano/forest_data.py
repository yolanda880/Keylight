"""Audited whole-session labels for the white-key RF experiments."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from .archive import _open_session, audit_session, read_midi
from .report import _Contact


@dataclass
class Take:
    manifest: dict
    group: str
    notes: dict
    frames: list
    contact: _Contact
    reference: list
    audit: dict

    def describe(self):
        counts = Counter(e["note"] for e in self.reference if e["kind"] == "KEY_DOWN")
        return dict(session_id=self.manifest["session_id"], source_session_id=self.group,
                    environment=self.manifest.get("environment"), acquisition=self.manifest.get("source"),
                    study_id=self.manifest.get("study_id"), assigned_split=self.manifest.get("split"),
                    frames=len(self.frames), fps=self.audit["performance_fps"],
                    reference_note_ons={note: counts[pitch] for note, pitch in self.notes.items()})


def load_take(path, role):
    path = Path(path)
    manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    group = manifest.get("source_session_id") or manifest.get("original_session_id") or manifest["session_id"]
    declared = manifest.get("split")
    if declared and declared != role:
        raise ValueError(f"{group} was reserved for {declared}, cannot use it for {role}")
    # Historical pilots have already been inspected during development. A new
    # validation or test recording needs a role assigned before performance.
    if declared is None and role != "train":
        raise ValueError(f"{group} has no preassigned split; only fit/development is allowed")
    outcome_file = path/"summary.json"
    if not outcome_file.is_file() or not json.loads(outcome_file.read_text(encoding="utf-8")).get("completed"):
        raise ValueError(f"Incomplete recording: {group}")
    audit = audit_session(path)
    events = read_midi(path)
    contact = _Contact(manifest, events, audit)
    if contact.reason:
        raise ValueError(f"{group}: {contact.reason}")
    notes = {k["note"]: k.get("midi") for k in manifest["keys"] if k["key_type"] == "white"}
    if not notes or None in notes.values() or len(set(notes.values())) != len(notes):
        raise ValueError("Each measured white key must have its own verified MIDI pitch")
    reference = [e for e in events if e.get("channel") == manifest["midi_anchor_channel"]
                 and e.get("kind") in ("KEY_DOWN", "KEY_UP") and e.get("note") in notes.values()]
    if not any(e["kind"] == "KEY_DOWN" for e in reference):
        raise ValueError(f"No measured white-key contacts on anchored MIDI channel: {group}")
    db = _open_session(path)
    try:
        # Include unobservable performance frames: their timestamps must reach
        # the unknown timeout just as they would in the live loop.
        rows = db.execute("""SELECT host_s,json_extract(analysis,'$.phase'),json_extract(analysis,'$.features')
                             FROM frames WHERE json_extract(analysis,'$.phase') != 'baseline' ORDER BY frame_id""")
        frames = [(stamp, phase, json.loads(feat)) for stamp, phase, feat in rows]
    finally:
        db.close()
    return Take(manifest, group, notes, frames, contact, reference, audit)


def split_takes(paths_by_role):
    groups = {}
    result = {}
    for role, paths in paths_by_role.items():
        result[role] = []
        for path in paths:
            take = load_take(path, role)
            if take.group in groups:
                raise ValueError(f"Duplicate original recording {take.group}: {groups[take.group]} and {role}")
            groups[take.group] = role
            result[role].append(take)
    return result
