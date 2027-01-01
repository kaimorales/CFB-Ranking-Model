"""Offline dry run using 2026 as a historical fixture. No 2027 predictions."""

from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from . import forward as f
from .evaluate import breakdown, read, replay


class ForwardTests(unittest.TestCase):
    def setUp(self):
        self.season = read(2026)
        self.target = self.season["weeks"][5]
        self.when = "2026-10-05T16:00Z"
        self.finished = False
        self.events = None
        self.output = Path(self.enterContext(TemporaryDirectory()))
        for name, value in [("YEAR", 2026), ("OUT", self.output), ("revision", lambda: "a" * 40),
                            ("now", lambda: datetime.fromisoformat(self.when))]:
            self.enterContext(patch.object(f, name, value))
        self.enterContext(patch.object(f.data, "fetch", self.fetch))
        self.enterContext(patch.object(f.data, "rankings", self.rankings))

    def rankings(self, year, week, kind, names):
        self.assertEqual((year, week, kind), (2026, 6, 1))
        return self.target["ap"], self.target["apDate"]

    def fetch(self, url):
        teams = self.season["teams"]
        if "standings" in url:
            entries = [dict(team=dict(location=t, id=v["id"])) for t, v in teams.items()]
            return dict(children=[dict(standings=dict(entries=entries))])
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(query["seasontype"], ["2"])
        w = int(query["week"][0])
        self.assertLessEqual(w, 6)
        scheduled = w == 6 and not self.finished
        status = "STATUS_SCHEDULED" if scheduled else "STATUS_FINAL"
        events = []
        for g in self.season["weeks"][w-1]["games"]:
            sides = [{"homeAway": side, "id": teams[g[side]]["id"],
                      "score": None if scheduled else g[side[0]+"p"]} for side in ("home", "away")]
            events.append(dict(season=dict(year=2026, type=2), week=dict(number=w), id=g["id"],
                               date=g["date"], status={"type": {"name": status}},
                               competitions=[dict(neutralSite=g["neutral"], competitors=sides)]))
        if self.events:
            self.events(w, events)
        return dict(events=events)

    def finalize(self):
        self.finished = True
        self.when = "2026-10-12T12:00Z"

    def test_grade_equals_historical_replay_and_preserves_snapshot(self):
        path = f.lock(6, 138)
        payload = path.read_bytes()
        locked = json.loads(payload)
        self.assertEqual(len(locked["order"]), 138)
        self.assertEqual(locked["through"], 5)
        self.assertEqual(locked["ap"], self.target["ap"])
        self.assertEqual(len(locked["games"]), len(self.target["games"]))
        self.assertTrue(all("hp" not in g and "ap" not in g for g in locked["games"]))
        self.finalize()
        grade = f.grade(6)
        truncated = dict(self.season, weeks=self.season["weeks"][:6])
        reference = breakdown(list(replay(truncated, use_efficiency=False)))
        for sample, counts in grade["summary"].items():
            for metric, value in counts.items():
                self.assertEqual(value, reference[sample][metric], (sample, metric))
        self.assertEqual(len(grade["games"]), len(self.target["games"]))
        self.assertEqual(path.read_bytes(), payload)

    def test_late_or_before_ap(self):
        for self.when in [self.target["games"][0]["date"], "2026-10-04T06:00Z"]:
            with self.assertRaisesRegex(ValueError, "AP publication"):
                f.lock(6, 138)
        self.assertFalse(list(self.output.iterdir()))

    def test_incomplete_field_poll_prior_or_duplicate_game(self):
        with self.assertRaisesRegex(ValueError, "field"):
            f.lock(6, 137)
        self.events = lambda w, events: events.append(events[0]) if w == 6 else None
        with self.assertRaisesRegex(ValueError, "duplicate"):
            f.lock(6, 138)
        self.events = lambda w, events: events.clear() if w == 2 else None
        with self.assertRaisesRegex(ValueError, "Empty"):
            f.lock(6, 138)
        self.events = None
        self.target["ap"].popitem()
        with self.assertRaisesRegex(ValueError, "AP poll"):
            f.lock(6, 138)
        self.assertFalse(list(self.output.iterdir()))

    def test_duplicate_lock_unfinished_slate_or_missing_lock(self):
        with self.assertRaises(FileNotFoundError):
            f.grade(6)
        f.lock(6, 138)
        with self.assertRaises(FileExistsError):
            f.lock(6, 138)
        with self.assertRaisesRegex(ValueError, "status"):
            f.grade(6)

    def test_changed_schedule_incomplete_snapshot_and_late_timestamp(self):
        path = f.lock(6, 138)
        self.finalize()
        self.events = lambda w, games: games.pop()
        with self.assertRaisesRegex(ValueError, "differs"):
            f.grade(6)
        self.events = None
        original = path.read_bytes()
        for bad in [{"created": self.when}, {"games": []}, {"order": []}, {"ratings": {}}]:
            path.write_text(json.dumps(dict(json.loads(original), **bad)))
            with self.assertRaises(ValueError):
                f.grade(6)
