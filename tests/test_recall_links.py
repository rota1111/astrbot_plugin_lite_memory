"""Recall provenance is only a candidate; fresh validated evidence earns credit."""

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

NOW = datetime(2026, 12, 11, 8, tzinfo=UTC)


class RecallLinksTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "test.sqlite3"
        self.store = Store(self.path)
        sid = self.store.capture("old", "user", "user:1", "A", "chat", "不吃香菜", NOW)
        self.mid = self.store.manual("user:1", "不吃香菜", sid, now=NOW)
        self.later = NOW + timedelta(days=1)
        self.sid = self.store.capture(
            "new", "user", "user:1", "A", "chat", "点菜不要放香菜", self.later
        )

    async def asyncTearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def candidates(self, ids=None, now=None):
        return self.store.candidates(
            {"user:1"}, message_ids=ids or [self.sid], now=now or self.later
        )

    def mark(self):
        self.store.mark_recalled(
            "new", "user:1", "chat", [self.mid, self.mid], self.later
        )

    async def test_hits_persist_without_strength_or_queue_changes(self):
        before = dict(self.store.db.execute("SELECT * FROM memories").fetchone())
        self.mark()
        self.mark()
        self.assertEqual(
            dict(self.store.db.execute("SELECT * FROM memories").fetchone()), before
        )
        self.assertEqual(self.store.pending()[0], [])
        self.store.close()
        self.store = Store(self.path)
        self.assertEqual(self.candidates()[0]["recalled_by"], [self.sid])
        self.assertEqual(self.candidates([999]), [])

    async def test_subject_session_and_chunk_boundaries(self):
        self.store.mark_recalled("new", "user:1", "different", [self.mid], self.later)
        self.assertEqual(self.candidates(), [])
        other = self.store.capture(
            "other", "user", "user:2", "B", "chat", "不吃香菜", NOW
        )
        foreign = self.store.manual("user:2", "不吃香菜", other, now=NOW)
        self.store.mark_recalled("new", "user:1", "chat", [foreign], self.later)
        self.assertEqual(self.candidates(), [])
        self.store.capture(
            "large", "user", "user:1", "A", "chat", "字" * 3100, self.later
        )
        self.store.mark_recalled("large", "user:1", "chat", [self.mid], self.later)
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM recall_hits").fetchone()[0], 2
        )
        self.assertEqual(self.candidates(), [])

    async def test_expired_hits_filtered_again_at_extraction(self):
        self.mark()
        self.assertEqual(self.candidates(now=NOW + timedelta(days=401)), [])
        self.store.forget(self.mid)
        self.assertEqual(self.candidates(), [])

    async def test_one_model_call_merges_and_awards_only_new_evidence(self):
        self.mark()
        calls = []

        async def model(prompt, system):
            calls.append(prompt)
            self.assertIn("recalled_by", prompt)
            self.assertIn("不吃香菜", prompt)
            proposal = {
                "content": "点餐不放香菜",
                "subject": "user:1",
                "kind": "preference",
                "relation": "support",
                "memory_id": self.mid,
                "evidence": [{"id": self.sid, "quote": "点菜不要放香菜"}],
            }
            return SimpleNamespace(
                completion_text=json.dumps({"memories": [proposal]}), usage=None
            )

        result = await Engine(self.store, model, {}).run(manual=True, now=self.later)
        self.assertEqual(result["memories"], 1)
        self.assertEqual(len(calls), 1)
        row = self.store.db.execute("SELECT * FROM memories").fetchone()
        self.assertEqual(row["content"], "不吃香菜")
        self.assertAlmostEqual(row["strength"], 89.8)
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM memories").fetchone()[0], 1
        )
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM evidence").fetchone()[0], 2
        )
        self.assertEqual(self.candidates(), [])
        await Engine(self.store, model, {}).run(manual=True, now=self.later)
        self.assertEqual(len(calls), 1)

    async def test_identical_faded_fact_is_learned_anew_without_restoring_old(self):
        with self.store.tx() as db:
            db.execute(
                "UPDATE memories SET strength=0,state='faded' WHERE id=?", (self.mid,)
            )

        async def model(prompt, system):
            proposal = {
                "content": "不吃香菜",
                "subject": "user:1",
                "kind": "preference",
                "relation": "new",
                "evidence": [{"id": self.sid, "quote": "不要放香菜"}],
            }
            return SimpleNamespace(
                completion_text=json.dumps({"memories": [proposal]}), usage=None
            )

        self.mark()
        self.assertEqual(self.candidates(), [])
        await Engine(self.store, model, {}).run(manual=True, now=self.later)
        old = self.store.db.execute(
            "SELECT * FROM memories WHERE id=?", (self.mid,)
        ).fetchone()
        self.assertEqual(old["state"], "faded")
        self.assertEqual(old["strength"], 0)
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM memories").fetchone()[0], 2
        )

    async def test_no_hit_still_extracts_new_fact(self):
        async def model(prompt, system):
            self.assertIn("已有记忆（参考，不是新证据）：[]", prompt)
            proposal = {
                "content": "点餐不放香菜",
                "subject": "user:1",
                "kind": "preference",
                "relation": "new",
                "evidence": [{"id": self.sid, "quote": "点菜不要放香菜"}],
            }
            return SimpleNamespace(
                completion_text=json.dumps({"memories": [proposal]}), usage=None
            )

        await Engine(self.store, model, {}).run(manual=True, now=self.later)
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM memories").fetchone()[0], 2
        )
