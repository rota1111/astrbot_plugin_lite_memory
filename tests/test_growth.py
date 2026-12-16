import json
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import Engine
from store import Store


class GrowthTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Store(Path(tmp.name) / "test.db")
        self.addCleanup(self.s.close)
        self.now = datetime.now(UTC)
        self.calls = 0

    async def batch(self, action, bad=False):
        self.now += timedelta(hours=1)
        key = str(self.now)
        a = self.s.capture(key, "user", "alice", "A", "chat", "别解释太长", self.now)
        b = self.s.capture(
            key + "b",
            "bot",
            "bot",
            "B",
            "chat",
            "我再解释一下",
            self.now,
            owner="alice",
        )

        async def model(prompt, system):
            self.calls += 1
            self.assertIn("reflections", prompt)
            ref = {"id": a, "quote": "别解释太长"}
            items = [
                {
                    "layer": "interaction",
                    "subject": "bob" if bad else "alice",
                    "action": action,
                    "content": "偏好简短交流",
                    "growth_id": 1,
                    "evidence": [ref],
                },
                {
                    "layer": "self",
                    "subject": "bot",
                    "action": action,
                    "content": "有时过度解释",
                    "growth_id": 2,
                    "evidence": [ref]
                    if bad
                    else [ref, {"id": b, "quote": "我再解释一下"}],
                },
            ]
            return SimpleNamespace(
                completion_text=json.dumps({"memories": [], "reflections": items})
            )

        await Engine(self.s, model, {}).run(manual=True, now=self.now)

    async def test_scope_decay_and_feedback(self):
        await self.batch("new")
        self.assertFalse(self.s.growth_text("alice", self.now))
        self.assertEqual(
            self.s.panel_records("interaction", state="learning")["total"], 1
        )
        await self.batch("support")
        await self.batch("support")
        self.assertEqual(self.calls, 3)
        self.assertIn("简短", self.s.growth_text("alice", self.now))
        self.assertNotIn("简短", self.s.growth_text("bob", self.now))
        self.assertIn("过度解释", self.s.growth_text("alice", self.now))
        self.assertFalse(self.s.growth_text("bob", self.now))
        self.assertEqual(self.s.panel_detail("self", 2)["source_count"], 6)
        self.assertFalse(self.s.growth_text("alice", self.now + timedelta(days=600)))
        await self.batch("weaken")
        self.assertFalse(self.s.growth_text("alice", self.now))
        with self.s.tx() as db:
            db.execute("UPDATE messages SET blocked=1 WHERE subject='alice'")
        self.assertIsNone(self.s.panel_detail("self", 2))

    async def test_reject_missing_bot_and_wrong_user(self):
        await self.batch("new", bad=True)
        self.assertFalse(self.s.growth_rows(self.now))
        self.assertEqual(self.s.status()["queued"], 0)

    async def test_group_extraction_separates_users(self):
        for user in ("alice", "bob"):
            self.s.capture(user, "user", user, user, "group", "同一个问题")
            self.s.capture(
                user + ":bot:x", "bot", "bot", "B", "group", "同一个回答", owner=user
            )
        self.s.enqueue()
        rows, rev = self.s.pending()
        self.assertEqual([r["owner"] for r in rows], ["alice", "alice"])
        self.s.commit_batch(
            "extract",
            rows,
            [
                {
                    "subject": "bot",
                    "kind": "agreement",
                    "content": "给甲的承诺",
                    "evidence": [{"id": rows[1]["id"], "quote": "同一个回答"}],
                }
            ],
            rev,
        )
        self.assertEqual(self.s.index_coverage("test", subject="alice"), (1, 0))
        self.assertEqual(self.s.index_coverage("test", subject="bob"), (0, 0))
        self.assertEqual([r["owner"] for r in self.s.pending()[0]], ["bob", "bob"])
        self.assertEqual(len(self.s.search("回答", raw=True, subject="bob")), 1)
