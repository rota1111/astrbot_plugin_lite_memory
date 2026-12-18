"""Small, source-backed shared memory store. No host or model dependencies."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from zoneinfo import ZoneInfo

SH = ZoneInfo("Asia/Shanghai")
try:
    from .growth import RULES, SCHEMA, Growth
    from .policy import policy
except ImportError:
    from growth import RULES, SCHEMA, Growth
    from policy import policy

KINDS = {"temporary", "event", "preference", "fact", "agreement", "experience"}


def stamp(now=None):
    return (now or datetime.now(UTC)).astimezone(UTC).isoformat()


def terms(text):
    """Unicode word tokens plus Chinese bigrams; works without extra packages."""
    words = re.findall(r"[a-z0-9_]{2,}|[\u3400-\u9fff]+", text.lower())
    result = []
    for word in words:
        if re.fullmatch(r"[\u3400-\u9fff]+", word):
            result.extend(word[i : i + 2] for i in range(len(word) - 1))
            if len(word) == 1:
                result.append(word)
        else:
            result.append(word)
    return list(dict.fromkeys(result))[:80]


def digest(text):
    return sha256(re.sub(r"\s+", "", text).lower().encode()).hexdigest()


def stated_date(quote, occurred):
    """Resolve only explicit dates or simple future date words from an original quote."""
    local = datetime.fromisoformat(occurred).astimezone(SH)
    match = re.search(r"(20\d\d)[年/.-](\d{1,2})[月/.-](\d{1,2})日?", quote)
    try:
        if match:
            return local.replace(
                year=int(match[1]),
                month=int(match[2]),
                day=int(match[3]),
                hour=0,
                minute=0,
                second=0,
                microsecond=0,
            )
        for word, delta in [("大后天", 3), ("后天", 2), ("明天", 1), ("今天", 0)]:
            if word in quote:
                return (local + timedelta(days=delta)).replace(
                    hour=0, minute=0, second=0, microsecond=0
                )
        match = re.search(r"(下周|这周|本周|周|星期)([一二三四五六日天])", quote)
        if match:
            weekday = "一二三四五六日".index(match[2].replace("天", "日"))
            base = local - timedelta(days=local.weekday())
            if match[1] == "下周":
                base += timedelta(days=7)
            elif match[1] in ("周", "星期") and weekday < local.weekday():
                base += timedelta(days=7)
            return (base + timedelta(days=weekday)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
    except ValueError:
        return None
    return None


class Store(Growth):
    def __init__(self, path, config=None):
        self.policy = policy(config)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        INSERT OR IGNORE INTO meta VALUES('revision','0');
        CREATE TABLE IF NOT EXISTS messages(
          id INTEGER PRIMARY KEY,event_key TEXT UNIQUE NOT NULL,role TEXT NOT NULL,
          subject TEXT NOT NULL,name TEXT NOT NULL,session TEXT NOT NULL,
          occurred TEXT NOT NULL,content TEXT NOT NULL,processed INTEGER NOT NULL DEFAULT 0,
          blocked INTEGER NOT NULL DEFAULT 0);
        CREATE INDEX IF NOT EXISTS messages_pending ON messages(blocked,processed,occurred,id);
        CREATE TABLE IF NOT EXISTS memories(
          id INTEGER PRIMARY KEY,layer TEXT NOT NULL,subject TEXT NOT NULL,
          content TEXT NOT NULL,kind TEXT NOT NULL,slot TEXT NOT NULL DEFAULT '',
          state TEXT NOT NULL DEFAULT 'active',created TEXT NOT NULL,confirmed TEXT NOT NULL,
          expires TEXT,fade TEXT,pinned INTEGER NOT NULL DEFAULT 0,
          weekly INTEGER NOT NULL DEFAULT 0,fingerprint TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS memories_state ON memories(state,layer,id);
        CREATE TABLE IF NOT EXISTS evidence(
          memory_id INTEGER NOT NULL REFERENCES memories(id),
          message_id INTEGER NOT NULL REFERENCES messages(id),quote TEXT NOT NULL,
          PRIMARY KEY(memory_id,message_id));
        CREATE TABLE IF NOT EXISTS recall_hits(
          message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
          memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
          PRIMARY KEY(message_id,memory_id));
        CREATE INDEX IF NOT EXISTS recall_hits_memory ON recall_hits(memory_id);
        CREATE TABLE IF NOT EXISTS lineage(
          parent INTEGER NOT NULL REFERENCES memories(id),child INTEGER NOT NULL REFERENCES memories(id),
          PRIMARY KEY(parent,child));
        CREATE TABLE IF NOT EXISTS tombstones(fingerprint TEXT PRIMARY KEY,created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(
          job_key TEXT PRIMARY KEY,task TEXT NOT NULL,finished TEXT NOT NULL,input_ids TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS usage(
          id INTEGER PRIMARY KEY,task TEXT NOT NULL,at TEXT NOT NULL,success INTEGER NOT NULL,
          input_tokens INTEGER,cache_tokens INTEGER,output_tokens INTEGER,error TEXT NOT NULL DEFAULT '');
        CREATE TABLE IF NOT EXISTS audit(
          id INTEGER PRIMARY KEY,at TEXT NOT NULL,action TEXT NOT NULL,memory_id INTEGER);
        CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(tokens);
        CREATE VIRTUAL TABLE IF NOT EXISTS message_fts USING fts5(tokens);
        """)
        self.db.commit()
        self._migrate(path)
        self.db.executescript(SCHEMA)
        self._normalize_subjects(path)
        with self.tx() as db:
            if not any(
                r[1] == "basis" for r in db.execute("PRAGMA table_info(growth)")
            ):
                db.execute(
                    "ALTER TABLE growth ADD COLUMN basis TEXT NOT NULL DEFAULT 'legacy'"
                )
        self._scope_users()

    def _scope_users(self):
        with self.tx() as db:
            if any(r[1] == "owner" for r in db.execute("PRAGMA table_info(messages)")):
                return
            db.execute("ALTER TABLE messages ADD COLUMN owner TEXT NOT NULL DEFAULT ''")
            db.execute("UPDATE messages SET owner=subject WHERE role='user'")
            db.execute(
                "CREATE INDEX messages_owner ON messages(owner,processed,eligible,occurred)"
            )
            # Private origins must match an observed sender. Group replies need
            # an exact triggering event. Never guess from message adjacency.
            private = {
                r[0]: r[1]
                for r in db.execute(
                    "SELECT session, subject FROM messages WHERE role='user' GROUP BY session HAVING count(DISTINCT subject)=1"
                )
                if r[0] == r[1].replace(":user:", ":FriendMessage:", 1)
                and ":user:" in r[1]
            }
            for r in db.execute(
                "SELECT id,event_key,session FROM messages WHERE role='bot'"
            ).fetchall():
                key, sep, _ = r["event_key"].rpartition(":bot:")
                owners = (
                    {
                        x[0]
                        for x in db.execute(
                            "SELECT owner FROM messages WHERE role='user' AND session=? AND event_key IN (?,?)",
                            (r["session"], key, key + ":chunk:0"),
                        )
                    }
                    if sep
                    else set()
                )
                if r["session"] in private:
                    owners.add(private[r["session"]])
                if len(owners) == 1:
                    db.execute(
                        "UPDATE messages SET owner=? WHERE id=?",
                        (owners.pop(), r["id"]),
                    )
            for table, links, fk in (
                ("memories", "evidence", "memory_id"),
                ("growth", "growth_sources", "growth_id"),
            ):
                for r in db.execute(
                    f"SELECT * FROM {table} WHERE subject='bot'"
                ).fetchall():
                    owners = {
                        x[0]
                        for x in db.execute(
                            f"SELECT m.owner FROM {links} e LEFT JOIN messages m ON m.id=e.message_id WHERE e.{fk}=?",
                            (r["id"],),
                        )
                    }
                    if len(owners) != 1 or not all(owners):
                        continue
                    owner = owners.pop()
                    if table == "growth":
                        db.execute(
                            "UPDATE growth SET subject=? WHERE id=?", (owner, r["id"])
                        )
                        continue
                    subject = "bot@" + owner
                    fp = digest(subject + "|" + r["content"])
                    db.execute(
                        "UPDATE memories SET subject=?,fingerprint=? WHERE id=?",
                        (subject, fp, r["id"]),
                    )
                    db.execute(
                        "UPDATE memory_vectors SET fingerprint=? WHERE memory_id=? AND fingerprint=?",
                        (fp, r["id"], r["fingerprint"]),
                    )
                    db.execute(
                        "INSERT OR IGNORE INTO tombstones SELECT ?,created FROM tombstones WHERE fingerprint=?",
                        (fp, r["fingerprint"]),
                    )

    @contextmanager
    def tx(self):
        with self.lock:
            try:
                self.db.execute("BEGIN IMMEDIATE")
                yield self.db
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def revision(self):
        with self.lock:
            return int(
                self.db.execute(
                    "SELECT value FROM meta WHERE key='revision'"
                ).fetchone()[0]
            )

    def bump(self):
        self.db.execute(
            "UPDATE meta SET value=CAST(value AS INTEGER)+1 WHERE key='revision'"
        )

    def capture(
        self, event_key, role, subject, name, session, content, now=None, *, owner=None
    ):
        owner = subject if role == "user" else owner or ""
        if not content.strip():
            return None
        if len(content) > 3000:
            first = None
            for i in range(0, len(content), 3000):
                source = self.capture(
                    event_key + ":chunk:" + str(i // 3000),
                    role,
                    subject,
                    name,
                    session,
                    content[i : i + 3000],
                    now,
                    owner=owner,
                )
                first = first or source
            return first
        with self.tx() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO messages(event_key,role,subject,name,session,occurred,content,owner) VALUES(?,?,?,?,?,?,?,?)",
                (
                    event_key,
                    role,
                    subject,
                    name,
                    session,
                    stamp(now),
                    content[:12000],
                    owner,
                ),
            )
            if cur.rowcount:
                db.execute(
                    "INSERT INTO message_fts(rowid,tokens) VALUES(?,?)",
                    (cur.lastrowid, " ".join(terms(content))),
                )
            row = db.execute(
                "SELECT id FROM messages WHERE event_key=?", (event_key,)
            ).fetchone()
            return row[0]

    def pending(self, task="extract", cutoff=None, char_limit=12000, *, owner=None):
        if task not in ("daily", "extract"):
            return [], self.revision()
        with self.lock:
            rows = self.db.execute(
                """SELECT * FROM messages WHERE processed=0 AND blocked=0 AND eligible=1 AND owner<>''
                AND owner=coalesce(?,(SELECT owner FROM messages WHERE processed=0 AND blocked=0
                AND eligible=1 AND owner<>'' ORDER BY occurred,id LIMIT 1))
                ORDER BY occurred,id LIMIT 100""",
                (owner,),
            ).fetchall()
            result = []
            chars = 0
            for row in rows:
                item = dict(row)
                size = len(json.dumps(item, ensure_ascii=False))
                if result and chars + size > char_limit:
                    break
                if size > char_limit:
                    item["content"] = item["content"][: max(100, char_limit - 1800)]
                result.append(item)
                chars += len(json.dumps(item, ensure_ascii=False))
            return result, self.revision()

    def _migrate(self, path):
        columns = {r["name"] for r in self.db.execute("PRAGMA table_info(memories)")}
        if "strength" not in columns:
            # SQLite online backup includes WAL; do this before altering legacy rows.
            if self.db.execute("SELECT count(*) FROM memories").fetchone()[0]:
                backup = sqlite3.connect(str(path) + ".pre-v02.sqlite3")
                self.db.backup(backup)
                backup.close()
            now = datetime.now(UTC)
            with self.tx() as db:
                db.execute(
                    "ALTER TABLE memories ADD COLUMN strength REAL NOT NULL DEFAULT 50"
                )
                db.execute(
                    "ALTER TABLE memories ADD COLUMN strength_at TEXT NOT NULL DEFAULT ''"
                )
                db.execute(
                    "ALTER TABLE memories ADD COLUMN conflicted INTEGER NOT NULL DEFAULT 0"
                )
                for row in db.execute("SELECT * FROM memories").fetchall():
                    value = self.policy[row["layer"] + "_initial"]
                    age = max(
                        0,
                        (now - datetime.fromisoformat(row["confirmed"])).total_seconds()
                        / 86400,
                    )
                    value = max(
                        0, value - age * self.policy[row["layer"] + "_decay_per_day"]
                    )
                    db.execute(
                        "UPDATE memories SET strength=?,strength_at=? WHERE id=?",
                        (100 if row["pinned"] else value, stamp(now), row["id"]),
                    )
        columns = {r["name"] for r in self.db.execute("PRAGMA table_info(messages)")}
        if "eligible" not in columns:
            self.db.execute(
                "ALTER TABLE messages ADD COLUMN eligible INTEGER NOT NULL DEFAULT 0"
            )
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS support_credits(
          memory_id INTEGER NOT NULL REFERENCES memories(id),
          message_id INTEGER NOT NULL REFERENCES messages(id),
          PRIMARY KEY(memory_id,message_id));
        CREATE TABLE IF NOT EXISTS memory_vectors(
          memory_id INTEGER NOT NULL REFERENCES memories(id),
          namespace TEXT NOT NULL,fingerprint TEXT NOT NULL,vector TEXT NOT NULL,
          PRIMARY KEY(memory_id,namespace));
        INSERT OR IGNORE INTO support_credits SELECT memory_id,message_id FROM evidence;
        """)
        self.db.commit()

    def _normalize_subjects(self, path):
        if self.db.execute(
            "SELECT 1 FROM meta WHERE key='stable_subjects_v1'"
        ).fetchone():
            return
        changes = []
        mapping = {}
        for row in self.db.execute(
            "SELECT id,subject,session FROM messages WHERE role='user'"
        ):
            platform = row["session"].split(":", 1)[0]
            if ":user:" not in row["subject"] or not platform:
                continue
            canonical = platform + ":user:" + row["subject"].split(":user:", 1)[1]
            mapping.setdefault(row["subject"], set()).add(canonical)
            if canonical != row["subject"]:
                changes.append((canonical, row["id"]))
        if changes:
            backup = sqlite3.connect(str(path) + ".pre-v021.sqlite3")
            self.db.backup(backup)
            backup.close()
        with self.tx() as db:
            db.executemany("UPDATE messages SET subject=? WHERE id=?", changes)
            for row in db.execute(
                "SELECT * FROM memories WHERE subject<>'bot'"
            ).fetchall():
                sources = {
                    r[0]
                    for r in db.execute(
                        "SELECT m.subject FROM evidence e JOIN messages m ON e.message_id=m.id WHERE e.memory_id=? AND m.role='user'",
                        (row["id"],),
                    )
                }
                canonical = next(iter(sources)) if len(sources) == 1 else None
                if not sources and len(mapping.get(row["subject"], ())) == 1:
                    canonical = next(iter(mapping[row["subject"]]))
                if not canonical or canonical == row["subject"]:
                    continue
                # Never reassign a fact across distinct user IDs.
                if (
                    ":user:" not in row["subject"]
                    or canonical.split(":user:", 1)[-1]
                    != row["subject"].split(":user:", 1)[-1]
                ):
                    continue
                fingerprint = digest(canonical + "|" + row["content"])
                db.execute(
                    "UPDATE memories SET subject=?,fingerprint=? WHERE id=?",
                    (canonical, fingerprint, row["id"]),
                )
                db.execute(
                    "UPDATE memory_vectors SET fingerprint=? WHERE memory_id=? AND fingerprint=?",
                    (fingerprint, row["id"], row["fingerprint"]),
                )
                db.execute(
                    "UPDATE memory_fts SET tokens=? WHERE rowid=?",
                    (" ".join(terms(row["content"] + " " + canonical)), row["id"]),
                )
                if db.execute(
                    "SELECT 1 FROM tombstones WHERE fingerprint=?",
                    (row["fingerprint"],),
                ).fetchone():
                    db.execute(
                        "INSERT OR IGNORE INTO tombstones VALUES(?,?)",
                        (fingerprint, stamp()),
                    )
            db.execute("INSERT INTO meta VALUES('stable_subjects_v1','1')")
            if changes:
                self.bump()

    def boundary(self, session):
        with self.lock:
            return self.db.execute(
                "SELECT coalesce(max(id),0) FROM messages WHERE session=?", (session,)
            ).fetchone()[0]

    def enqueue(self, session=None, boundary=None, *, owner=None):
        with self.tx() as db:
            sql = "UPDATE messages SET eligible=1 WHERE processed=0 AND blocked=0 AND owner<>''"
            args = []
            if session is not None:
                sql += " AND session=? AND id<=?"
                args = [session, boundary]
            if owner is not None:
                sql += " AND owner=?"
                args.append(owner)
            return db.execute(sql, args).rowcount

    def _decay(self, row, now):
        value = row["strength"]
        if row["pinned"]:
            return 100.0
        age = max(
            0,
            (now - datetime.fromisoformat(row["strength_at"])).total_seconds() / 86400,
        )
        return max(0, value - age * self.policy[row["layer"] + "_decay_per_day"])

    def _promote(self, mid, now):
        row = self.db.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
        if (
            row["layer"] != "mid"
            or row["state"] != "active"
            or row["conflicted"]
            or row["kind"] == "temporary"
        ):
            return False
        if row["expires"] and row["expires"] <= stamp(now):
            return False
        dates = {
            datetime.fromisoformat(r[0]).astimezone(SH).date()
            for r in self.db.execute(
                "SELECT m.occurred FROM evidence e JOIN messages m ON m.id=e.message_id WHERE e.memory_id=? AND m.role='user' AND m.subject=? AND m.blocked=0",
                (mid, row["subject"]),
            )
        }
        if (
            row["strength"] >= self.policy["promotion_threshold"]
            and len(dates) >= self.policy["promotion_min_days"]
        ):
            self.db.execute(
                "UPDATE memories SET layer='long',strength=?,strength_at=? WHERE id=?",
                (self.policy["long_initial"], stamp(now), mid),
            )
            return True
        return False

    def _put(
        self,
        layer,
        subject,
        content,
        kind,
        slot,
        evidence,
        now,
        *,
        pinned=False,
        explicit=False,
        due=None,
        target_id=None,
    ):
        fp = digest(subject + "|" + content)
        if explicit:
            self.db.execute("DELETE FROM tombstones WHERE fingerprint=?", (fp,))
        if (
            self.db.execute(
                "SELECT 1 FROM tombstones WHERE fingerprint=?", (fp,)
            ).fetchone()
            and not explicit
        ):
            return None
        existing = (
            self.db.execute(
                "SELECT * FROM memories WHERE id=? AND subject=? AND state IN ('active','archived','faded')",
                (target_id, subject),
            ).fetchone()
            if target_id
            else self.db.execute(
                "SELECT * FROM memories WHERE fingerprint=? AND state IN ('active','archived','faded') ORDER BY layer DESC LIMIT 1",
                (fp,),
            ).fetchone()
        )
        # A naturally forgotten fact may be learned anew, never merged or credited.
        if existing is not None and not explicit and self._decay(existing, now) <= 0:
            existing = None
        confirmed = max(
            (
                self.db.execute(
                    "SELECT occurred FROM messages WHERE id=?", (i,)
                ).fetchone()[0]
                for i in evidence
            ),
            default=stamp(now),
        )
        expires = (
            stamp(due + timedelta(days=8)) if due is not None and not pinned else None
        )
        if existing:
            mid = existing["id"]
            value = self._decay(existing, now)
            credited = {
                r[0]
                for r in self.db.execute(
                    "SELECT message_id FROM support_credits WHERE memory_id=?", (mid,)
                )
            }
            old_days = {
                datetime.fromisoformat(r[0]).astimezone(SH).date()
                for r in self.db.execute(
                    "SELECT m.occurred FROM support_credits c JOIN messages m ON m.id=c.message_id WHERE c.memory_id=?",
                    (mid,),
                )
            }
            new_days = set()
            for sid in set(evidence) - credited:
                source = self.db.execute(
                    "SELECT * FROM messages WHERE id=?", (sid,)
                ).fetchone()
                day = datetime.fromisoformat(source["occurred"]).astimezone(SH).date()
                if (
                    source["role"] == "user"
                    and source["subject"] == subject
                    and source["occurred"] > existing["confirmed"]
                    and day not in old_days
                ):
                    new_days.add(day)
            value = min(
                100,
                value
                + len(new_days) * self.policy[existing["layer"] + "_support_gain"],
            )
            state = existing["state"]
            # Retrieval never refreshes. Only a fresh same-person user source can restore.
            if (
                new_days
                and value > self.policy["archive_threshold"]
                and not existing["conflicted"]
                and (not existing["expires"] or existing["expires"] > stamp(now))
            ):
                state = "active"
            self.db.execute(
                "UPDATE memories SET strength=?,strength_at=?,confirmed=?,state=?,pinned=MAX(pinned,?) WHERE id=?",
                (
                    100 if pinned or existing["pinned"] else value,
                    stamp(now),
                    max(confirmed, existing["confirmed"]),
                    state,
                    int(pinned),
                    mid,
                ),
            )
            if explicit:
                self.db.execute(
                    "UPDATE memories SET layer='long',strength=?,state='active',conflicted=0 WHERE id=?",
                    (100 if pinned else self.policy["long_initial"], mid),
                )
        else:
            value = 100 if pinned else self.policy[layer + "_initial"]
            age = max(
                0, (now - datetime.fromisoformat(confirmed)).total_seconds() / 86400
            )
            if not pinned:
                value = max(0, value - age * self.policy[layer + "_decay_per_day"])
            state = (
                "active"
                if value > self.policy["archive_threshold"]
                else ("faded" if value <= 0 else "archived")
            )
            cur = self.db.execute(
                "INSERT INTO memories(layer,subject,content,kind,slot,created,confirmed,expires,fade,pinned,fingerprint,strength,strength_at,state) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    layer,
                    subject,
                    content,
                    kind,
                    slot,
                    stamp(now),
                    confirmed,
                    expires,
                    None,
                    int(pinned),
                    fp,
                    value,
                    stamp(now),
                    state,
                ),
            )
            mid = cur.lastrowid
            self.db.execute(
                "INSERT INTO memory_fts(rowid,tokens) VALUES(?,?)",
                (mid, " ".join(terms(content + " " + subject))),
            )
        for sid, quote in evidence.items():
            self.db.execute(
                "INSERT OR IGNORE INTO evidence VALUES(?,?,?)", (mid, sid, quote)
            )
            self.db.execute(
                "INSERT OR IGNORE INTO support_credits VALUES(?,?)", (mid, sid)
            )
        self._promote(mid, now)
        return mid

    def mark_recalled(self, event_key, subject, session, memory_ids, now=None):
        """Persist bounded candidates for raw user messages; never alter strength."""
        now = now or datetime.now(UTC)
        prefix = event_key + ":chunk:"
        with self.tx() as db:
            sources = db.execute(
                "SELECT id FROM messages WHERE subject=? AND session=? AND role='user' "
                "AND processed=0 AND blocked=0 AND (event_key=? OR substr(event_key,1,?)=?)",
                (subject, session, event_key, len(prefix), prefix),
            ).fetchall()
            for mid in dict.fromkeys(memory_ids):
                row = db.execute(
                    "SELECT * FROM memories WHERE id=? AND subject=? AND state IN ('active','archived')",
                    (mid, subject),
                ).fetchone()
                if row is None or self._decay(row, now) <= 0:
                    continue
                for source in sources:
                    db.execute(
                        "INSERT OR IGNORE INTO recall_hits SELECT ?,? WHERE "
                        "(SELECT count(*) FROM recall_hits WHERE message_id=?)<12",
                        (source["id"], mid, source["id"]),
                    )

    def candidates(self, subjects, limit=40, *, message_ids=None, now=None):
        """Reconcile only batch-linked hits when message IDs are supplied."""
        now = now or datetime.now(UTC)
        with self.lock:
            linked = {}
            if message_ids is not None:
                ids = list(dict.fromkeys(message_ids))
                if not ids:
                    return []
                slots = ",".join("?" for _ in ids)
                for hit in self.db.execute(
                    f"SELECT h.memory_id,h.message_id FROM recall_hits h "
                    f"JOIN messages m ON m.id=h.message_id JOIN memories r ON r.id=h.memory_id "
                    f"WHERE h.message_id IN ({slots}) AND m.blocked=0 AND m.processed=0 "
                    "AND m.role='user' AND m.subject=r.subject",
                    ids,
                ):
                    linked.setdefault(hit["memory_id"], []).append(hit["message_id"])
                if not linked:
                    return []
            result = []
            for subject in sorted(subjects):
                rows = self.db.execute(
                    "SELECT * FROM memories WHERE subject=? AND state IN ('active','archived','conflicted') ORDER BY confirmed DESC",
                    (subject,),
                )
                count = 0
                for row in rows:
                    if (
                        message_ids is not None and row["id"] not in linked
                    ) or self._decay(row, now) <= 0:
                        continue
                    item = {
                        k: row[k]
                        for k in (
                            "id",
                            "subject",
                            "content",
                            "kind",
                            "slot",
                            "state",
                            "confirmed",
                        )
                    }
                    if message_ids is not None:
                        item["recalled_by"] = sorted(linked[row["id"]])
                    result.append(item)
                    count += 1
                    if count >= limit:
                        break
            return result[:80]

    def commit_batch(
        self,
        task,
        rows,
        proposals,
        revision,
        now=None,
        candidates=(),
        reflections=(),
        growth_candidates=(),
    ):
        if task not in ("daily", "extract"):
            raise ValueError("长期晋升为纯规则，不接受模型提案")
        now = now or datetime.now(UTC)
        ids = [r["id"] for r in rows]
        key = "extract:" + digest(json.dumps(ids))
        with self.tx() as db:
            if self.revision() != revision:
                raise ValueError("记忆已修改，稍后重新整理")
            if db.execute("SELECT 1 FROM jobs WHERE job_key=?", (key,)).fetchone():
                return 0
            owners = {r["owner"] for r in rows}
            if len(owners) != 1 or not all(owners):
                raise ValueError("提炼必须限定单一用户")
            owner = owners.pop()
            available = {r["id"]: r for r in rows}
            offered = {r["id"] for r in candidates}
            accepted = []
            targets_seen = set()
            # Validate the ENTIRE response before writing anything or checkpointing.
            if len(proposals) > 16:
                raise ValueError("单批记忆超过16条")
            for proposal in proposals:
                if not isinstance(proposal, dict):
                    raise ValueError("记忆格式错误")
                content = proposal.get("content", "")
                subject = proposal.get("subject", "")
                kind = proposal.get("kind", "fact")
                refs = proposal.get("evidence", [])
                relation = proposal.get("relation", "new")
                target = proposal.get("memory_id")
                if (
                    not isinstance(content, str)
                    or not content.strip()
                    or len(content) > 600
                    or not isinstance(subject, str)
                    or kind not in KINDS
                    or not isinstance(refs, list)
                    or len(refs) > 4
                    or not refs
                ):
                    raise ValueError("记忆内容、人物或证据无效")
                if subject == "bot" and kind not in ("preference", "agreement"):
                    raise ValueError("机器人只能保留观点或承诺")
                evidence = {}
                for ref in refs:
                    if not isinstance(ref, dict) or type(ref.get("id")) is not int:
                        raise ValueError("来源编号错误")
                    source = available.get(ref["id"])
                    quote = ref.get("quote", "")
                    if (
                        not source
                        or source["blocked"]
                        or not isinstance(quote, str)
                        or len(quote.strip()) < 2
                        or quote not in source["content"]
                    ):
                        raise ValueError("无法核对原话")
                    if source["subject"] != subject or source["role"] != (
                        "bot" if subject == "bot" else "user"
                    ):
                        raise ValueError("证据人物不符")
                    evidence[ref["id"]] = quote
                old = None
                if relation not in ("new", "support", "update", "conflict"):
                    raise ValueError("未知证据关系")
                if relation != "new":
                    if type(target) is not int or target not in offered:
                        raise ValueError("关联记忆未提供给本批模型")
                    if target in targets_seen:
                        raise ValueError("同一批对同一旧记忆只能提出一个合并后的关系")
                    targets_seen.add(target)
                    old = db.execute(
                        "SELECT * FROM memories WHERE id=? AND subject=? AND state IN ('active','archived','conflicted')",
                        (target, subject),
                    ).fetchone()
                    if not old or subject == "bot" or self._decay(old, now) <= 0:
                        raise ValueError("仅用户新证据可支持或修订本人记忆")
                    if relation == "support" and old["conflicted"]:
                        raise ValueError("冲突记忆需要明确修订，不能直接增强")
                    if any(
                        available[i]["occurred"] <= old["confirmed"] for i in evidence
                    ):
                        raise ValueError("旧证据不能更新新记忆")
                due = None
                if kind in ("event", "agreement"):
                    for sid, quote in evidence.items():
                        anchored = stated_date(quote, available[sid]["occurred"])
                        if anchored and anchored.date().isoformat() == proposal.get(
                            "due_date"
                        ):
                            due = anchored
                            break
                if proposal.get("long_term") and (
                    subject == "bot"
                    or not any(
                        re.search(r"长期记住|一直记住", q) for q in evidence.values()
                    )
                ):
                    raise ValueError("长期记住需要用户明确原话")
                if subject == "bot":
                    subject = "bot@" + owner
                accepted.append(
                    (proposal, content.strip(), subject, kind, evidence, old, due)
                )
            inserted = 0
            for proposal, content, subject, kind, evidence, old, due in accepted:
                relation = proposal.get("relation", "new")
                target = proposal.get("memory_id")
                if relation == "conflict":
                    db.execute(
                        "UPDATE memories SET conflicted=1,state='conflicted' WHERE id=?",
                        (target,),
                    )
                    for sid, quote in evidence.items():
                        db.execute(
                            "INSERT OR IGNORE INTO evidence VALUES(?,?,?)",
                            (target, sid, quote),
                        )
                    inserted += 1
                    continue
                if relation == "support":
                    # Do not replace stored content with a model paraphrase.
                    content, kind, slot = old["content"], old["kind"], old["slot"]
                else:
                    slot = str(proposal.get("slot", ""))[:80]
                if relation == "update":
                    self._invalidate(target, "superseded", False)
                mid = self._put(
                    "long" if proposal.get("long_term") else "mid",
                    subject,
                    content,
                    kind,
                    slot,
                    evidence,
                    now,
                    due=due,
                    target_id=target if relation == "support" else None,
                )
                if mid:
                    if proposal.get("long_term") and relation == "support":
                        db.execute(
                            "UPDATE memories SET layer='long',strength=?,strength_at=? WHERE id=?",
                            (self.policy["long_initial"], stamp(now), mid),
                        )
                    inserted += 1
            self.apply_growth(reflections, available, growth_candidates, now)
            db.executemany(
                "UPDATE messages SET processed=1 WHERE id=?", [(i,) for i in ids]
            )
            db.execute(
                "INSERT INTO jobs VALUES(?,?,?,?)",
                (key, "extract", stamp(now), json.dumps(ids)),
            )
            self.bump()
            return inserted

    def _invalidate(self, memory_id, state, block_sources):
        queue, seen = [memory_id], set()
        while queue:
            mid = queue.pop()
            if mid in seen:
                continue
            seen.add(mid)
            row = self.db.execute(
                "SELECT fingerprint FROM memories WHERE id=?", (mid,)
            ).fetchone()
            if not row:
                continue
            self.db.execute("UPDATE memories SET state=? WHERE id=?", (state, mid))
            self.db.execute("DELETE FROM memory_vectors WHERE memory_id=?", (mid,))
            if block_sources:
                self.db.execute(
                    "INSERT OR IGNORE INTO tombstones VALUES(?,?)", (row[0], stamp())
                )
            queue.extend(
                r[0]
                for r in self.db.execute(
                    "SELECT child FROM lineage WHERE parent=?", (mid,)
                )
            )
            queue.extend(
                r[0]
                for r in self.db.execute(
                    "SELECT parent FROM lineage WHERE child=?", (mid,)
                )
            )
            if block_sources:
                sources = [
                    r[0]
                    for r in self.db.execute(
                        "SELECT message_id FROM evidence WHERE memory_id=?", (mid,)
                    )
                ]
                for source in sources:
                    self.db.execute(
                        "UPDATE messages SET blocked=1,content='[已忘记]' WHERE id=?",
                        (source,),
                    )
                    self.db.execute("DELETE FROM message_fts WHERE rowid=?", (source,))
                    queue.extend(
                        r[0]
                        for r in self.db.execute(
                            "SELECT memory_id FROM evidence WHERE message_id=?",
                            (source,),
                        )
                    )
        if block_sources and seen:
            self.db.executemany(
                "DELETE FROM evidence WHERE memory_id=?", [(i,) for i in seen]
            )

    def can_edit(self, mid, subject):
        with self.lock:
            return (
                self.db.execute(
                    "SELECT 1 FROM memories WHERE id=? AND subject=?", (mid, subject)
                ).fetchone()
                is not None
            )

    def manual(
        self,
        subject,
        content,
        source_id,
        *,
        kind="fact",
        pinned=False,
        replace_id=None,
        now=None,
    ):
        with self.tx():
            if replace_id is not None:
                row = self.db.execute(
                    "SELECT subject,pinned,kind FROM memories WHERE id=?", (replace_id,)
                ).fetchone()
                if not row or row["subject"] != subject:
                    raise ValueError("记忆编号不存在")
                subject = row[0]
                pinned = bool(row["pinned"])
                kind = row["kind"]
                self._invalidate(replace_id, "superseded", True)
            mid = self._put(
                "long",
                subject,
                content[:600],
                kind,
                "",
                {source_id: content[:600]},
                now or datetime.now(UTC),
                pinned=pinned,
                explicit=True,
            )
            self.db.execute("UPDATE messages SET processed=1 WHERE id=?", (source_id,))
            self.db.execute(
                "INSERT INTO audit(at,action,memory_id) VALUES(?,?,?)",
                (stamp(now), "edit" if replace_id else "remember", mid),
            )
            self.bump()
            return mid

    def forget(self, mid, *, subject=None):
        with self.tx():
            if not self.db.execute(
                "SELECT 1 FROM memories WHERE id=? AND (? IS NULL OR subject IN (?,?))",
                (mid, subject, subject, "bot@" + (subject or "")),
            ).fetchone():
                raise ValueError("记忆编号不存在")
            self._invalidate(mid, "forgotten", True)
            self.db.execute(
                "INSERT INTO audit(at,action,memory_id) VALUES(?,?,?)",
                (stamp(), "forget", mid),
            )
            self.bump()

    def maintain(self, now=None):
        now = now or datetime.now(UTC)
        with self.tx() as db:
            changed = False
            promoted = 0
            for row in db.execute(
                "SELECT * FROM memories WHERE state IN ('active','archived','faded')"
            ).fetchall():
                value = self._decay(row, now)
                state = row["state"]
                if not row["pinned"]:
                    if value <= 0:
                        state = "faded"
                    elif value <= self.policy["archive_threshold"] or (
                        row["expires"] and row["expires"] <= stamp(now)
                    ):
                        state = "archived"
                # Old archived rows never resurrect just because policy settings changed.
                changed |= value != row["strength"] or state != row["state"]
                db.execute(
                    "UPDATE memories SET strength=?,strength_at=?,state=? WHERE id=?",
                    (value, stamp(now), state, row["id"]),
                )
                promoted += self._promote(row["id"], now)
            if changed or promoted:
                self.bump()
            # Leave evidence and credit history intact; raw cleanup never affects supported memories.
            db.execute(
                "DELETE FROM message_fts WHERE rowid IN (SELECT id FROM messages WHERE processed=1 AND occurred<? AND id NOT IN (SELECT message_id FROM evidence) AND id NOT IN (SELECT message_id FROM growth_sources) AND id NOT IN (SELECT message_id FROM support_credits))",
                (stamp(now - timedelta(days=90)),),
            )
            db.execute(
                "DELETE FROM messages WHERE processed=1 AND occurred<? AND id NOT IN (SELECT message_id FROM evidence) AND id NOT IN (SELECT message_id FROM growth_sources) AND id NOT IN (SELECT message_id FROM support_credits)",
                (stamp(now - timedelta(days=90)),),
            )
            return promoted

    def search(
        self, query, *, limit=6, historical=False, raw=False, now=None, subject=None
    ):
        if not raw:
            raise ValueError("中长期记忆请使用语义检索；本接口仅查询原话")
        query_terms = terms(query)
        if not query_terms:
            return []
        expression = " OR ".join('"' + t + '"' for t in query_terms)
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT m.*,bm25(message_fts) AS rank FROM message_fts JOIN messages m ON m.id=message_fts.rowid WHERE message_fts MATCH ? AND m.blocked=0 AND (? IS NULL OR m.owner=?) ORDER BY rank LIMIT ?",
                    (expression, subject, subject, min(limit, 10)),
                )
            ]

    def _readable(self, row, now, historical=False):
        if row["state"] not in (("active", "archived") if historical else ("active",)):
            return False
        value = self._decay(row, now)
        if not row["pinned"] and (
            value <= 0
            or (
                not historical
                and (
                    value <= self.policy["archive_threshold"]
                    or (row["expires"] and row["expires"] <= stamp(now))
                )
            )
        ):
            return False
        return not row["conflicted"]

    def unindexed(self, space, limit=16):
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT m.* FROM memories m LEFT JOIN memory_vectors v ON v.memory_id=m.id AND v.namespace=? AND v.fingerprint=m.fingerprint WHERE m.state IN ('active','archived') AND v.memory_id IS NULL ORDER BY m.id LIMIT ?",
                    (space, limit),
                )
            ]

    def save_vector(self, row, space, vector):
        with self.tx() as db:
            current = db.execute(
                "SELECT * FROM memories WHERE id=? AND fingerprint=? AND state IN ('active','archived','faded','conflicted')",
                (row["id"], row["fingerprint"]),
            ).fetchone()
            if not current:
                return 0
            # A changed dimension within the same namespace requires explicit provider reconfiguration.
            old = db.execute(
                "SELECT vector FROM memory_vectors WHERE namespace=? LIMIT 1", (space,)
            ).fetchone()
            if old and len(json.loads(old[0])) != len(vector):
                raise ValueError("向量维度变化，请重建索引")
            db.execute(
                "INSERT OR REPLACE INTO memory_vectors VALUES(?,?,?,?)",
                (row["id"], space, row["fingerprint"], json.dumps(vector)),
            )
            return 1

    def index_coverage(self, space, *, historical=False, subject=None, now=None):
        now = now or datetime.now(UTC)
        with self.lock:
            eligible = indexed = 0
            for row in self.db.execute(
                "SELECT m.*,v.fingerprint AS indexed_fingerprint FROM memories m LEFT JOIN memory_vectors v ON v.memory_id=m.id AND v.namespace=?",
                (space,),
            ):
                if subject is not None and row["subject"] not in (
                    subject,
                    "bot@" + subject,
                ):
                    continue
                if not self._readable(row, now, historical):
                    continue
                eligible += 1
                indexed += int(row["indexed_fingerprint"] == row["fingerprint"])
            return eligible, indexed

    def vector_search(
        self,
        space,
        vector,
        *,
        limit=6,
        historical=False,
        subject=None,
        minimum=0.45,
        now=None,
    ):
        now = now or datetime.now(UTC)
        with self.lock:
            scored = []
            for row in self.db.execute(
                "SELECT m.*,v.vector FROM memories m JOIN memory_vectors v ON m.id=v.memory_id AND m.fingerprint=v.fingerprint WHERE v.namespace=?",
                (space,),
            ):
                if subject is not None and row["subject"] not in (
                    subject,
                    "bot@" + subject,
                ):
                    continue
                if not self._readable(row, now, historical):
                    continue
                other = json.loads(row["vector"])
                if len(other) != len(vector):
                    continue
                similarity = sum(a * b for a, b in zip(vector, other))
                if similarity < minimum:
                    continue
                item = dict(row)
                item.pop("vector")
                item["strength"] = self._decay(row, now)
                if (
                    historical
                    and not row["pinned"]
                    and (
                        item["strength"] <= self.policy["archive_threshold"]
                        or (row["expires"] and row["expires"] <= stamp(now))
                    )
                ):
                    item["state"] = "archived"
                item["sources"] = [
                    dict(e)
                    for e in self.db.execute(
                        "SELECT m.id,m.name,m.subject,m.session,m.occurred,e.quote FROM evidence e JOIN messages m ON m.id=e.message_id WHERE e.memory_id=? AND m.blocked=0 ORDER BY m.occurred DESC LIMIT 4",
                        (row["id"],),
                    )
                ]
                item["similarity"] = similarity
                scored.append((similarity, item["strength"], item))
            scored.sort(key=lambda p: (p[0], p[1]), reverse=True)
            result = []
            seen = set()
            for _, _, item in scored:
                if item["fingerprint"] in seen:
                    continue
                seen.add(item["fingerprint"])
                result.append(item)
                if len(result) >= limit:
                    break
            return result

    def core(self, subject, now=None):
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT * FROM memories WHERE subject=? AND layer='long' AND state='active' AND (pinned=1 OR slot IN ('称呼','姓名','name','address','称呼边界')) AND (expires IS NULL OR expires>=?) ORDER BY pinned DESC,confirmed DESC LIMIT 2",
                    (subject, stamp(now)),
                )
                if self._readable(r, now or datetime.now(UTC))
            ]

    @staticmethod
    def _like(value):
        return (
            "%"
            + value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            + "%"
        )

    def panel_status(self, space=None):
        with self.lock:
            counts = {
                layer: self.panel_records(layer, size=1)["total"]
                for layer in ("short", "mid", "long", *RULES)
            }
            return {
                "counts": counts,
                "queued": self.db.execute(
                    "SELECT count(*) FROM messages WHERE eligible=1 AND processed=0 AND blocked=0"
                ).fetchone()[0],
                "indexed": self.db.execute(
                    "SELECT count(*) FROM memory_vectors WHERE namespace=?", (space,)
                ).fetchone()[0]
                if space
                else 0,
                "states": [
                    dict(r)
                    for r in self.db.execute(
                        "SELECT layer,state,count(*) AS count FROM memories GROUP BY layer,state"
                    )
                ],
                "updated_at": stamp(),
            }

    def _panel_memory(self, row, now):
        item = dict(row)
        item["strength"] = round(self._decay(row, now), 2)
        if row["state"] == "forgotten":
            item["content"] = "[已主动忘记]"
            item["slot"] = ""
        elif row["state"] in ("active", "archived") and not row["pinned"]:
            if item["strength"] <= 0:
                item["state"] = "faded"
            elif item["strength"] <= self.policy["archive_threshold"] or (
                row["expires"] and row["expires"] <= stamp(now)
            ):
                item["state"] = "archived"
        item["decay_per_day"] = (
            0 if row["pinned"] else self.policy[row["layer"] + "_decay_per_day"]
        )
        return item

    def panel_records(
        self, layer="short", query="", state="", subject="", page=1, size=20
    ):
        if (
            layer not in ("short", "mid", "long", *RULES)
            or not 1 <= page <= 100000
            or not 1 <= size <= 50
        ):
            raise ValueError("分页或层级错误")
        if (
            not isinstance(query, str)
            or len(query) > 200
            or not isinstance(subject, str)
            or len(subject) > 200
        ):
            raise ValueError("搜索过长")
        if layer in RULES:
            if state not in ("", "active", "learning"):
                raise ValueError("状态错误")
            rows = [
                r
                for r in self.growth_rows(datetime.now(UTC), layer=layer)
                if (not state or state == r["state"])
                and query.casefold() in r["content"].casefold()
                and subject.casefold() in r["subject"].casefold()
            ]
            items = rows[(page - 1) * size : page * size]
            for item in items:
                item["preview"] = item.pop("content")
            return {
                "items": items,
                "total": len(rows),
                "page": page,
                "size": size,
                "layer": layer,
            }
        clauses = []
        args = []
        if layer == "short":
            table = "messages"
            clauses.append("processed=0")
            if state not in ("", "pending", "queued", "processed", "blocked"):
                raise ValueError("状态错误")
            if state == "blocked":
                clauses.append("blocked=1")
            else:
                clauses.append("blocked=0")
            if state == "pending":
                clauses.append("processed=0")
            elif state == "queued":
                clauses.append("processed=0 AND eligible=1")
            elif state == "processed":
                clauses.append("processed=1")
            order = "occurred DESC,id DESC"
            columns = "id,role,subject,name,session,occurred,content,processed,eligible,blocked"
        else:
            table = "memories"
            clauses.append("layer=?")
            args.append(layer)
            if state not in (
                "",
                "active",
                "archived",
                "faded",
                "conflicted",
                "superseded",
                "forgotten",
            ):
                raise ValueError("状态错误")
            if state:
                clauses.append("state=?")
                args.append(state)
            order = "confirmed DESC,id DESC"
            columns = "id,layer,subject,content,kind,slot,state,created,confirmed,expires,pinned,strength,strength_at,conflicted"
        if query:
            # Forgotten content cannot be recovered through text-filter side channels.
            clauses.append("content LIKE ? ESCAPE '\\'")
            args.append(self._like(query))
            if layer != "short":
                clauses.append("state<>'forgotten'")
        if subject:
            clauses.append("subject LIKE ? ESCAPE '\\'")
            args.append(self._like(subject))
        where = " AND ".join(clauses) or "1=1"
        with self.lock:
            now = datetime.now(UTC)
            if layer == "short":
                total = self.db.execute(
                    f"SELECT count(*) FROM {table} WHERE {where}", args
                ).fetchone()[0]
                rows = self.db.execute(
                    f"SELECT {columns} FROM {table} WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
                    [*args, size, (page - 1) * size],
                ).fetchall()
                items = [dict(r) for r in rows]
            else:
                rows = self.db.execute(
                    f"SELECT {columns} FROM {table} WHERE {where} ORDER BY {order}",
                    args,
                ).fetchall()
                # Evaluate decay at read time, even before background maintenance.
                visible = [self._panel_memory(r, now) for r in rows]
                visible = [r for r in visible if r["state"] != "faded"]
                total = len(visible)
                items = visible[(page - 1) * size : page * size]
            for item in items:
                item["preview"] = item.pop("content")[:240]
            return {
                "items": items,
                "total": total,
                "page": page,
                "size": size,
                "layer": layer,
            }

    def panel_detail(self, layer, record_id):
        if (
            layer not in ("short", "mid", "long", *RULES)
            or type(record_id) is not int
            or record_id <= 0
        ):
            raise ValueError("参数无效")
        if layer in RULES:
            return self.growth_detail(layer, record_id)
        with self.lock:
            if layer == "short":
                row = self.db.execute(
                    "SELECT id,role,subject,name,session,occurred,content,processed,eligible,blocked FROM messages WHERE id=?",
                    (record_id,),
                ).fetchone()
                return {"record": dict(row), "sources": []} if row else None
            row = self.db.execute(
                "SELECT * FROM memories WHERE id=? AND layer=?", (record_id, layer)
            ).fetchone()
            if not row:
                return None
            item = self._panel_memory(row, datetime.now(UTC))
            # Expose human-readable fields only, not hashes, vectors or raw credential config.
            for key in ("fingerprint", "weekly", "fade", "strength_at"):
                item.pop(key, None)
            sources = []
            if row["state"] != "forgotten":
                sources = [
                    dict(r)
                    for r in self.db.execute(
                        "SELECT m.id,m.role,m.subject,m.name,m.session,m.occurred,e.quote FROM evidence e JOIN messages m ON m.id=e.message_id WHERE e.memory_id=? AND m.blocked=0 ORDER BY m.occurred DESC LIMIT 50",
                        (record_id,),
                    )
                ]
            count = self.db.execute(
                "SELECT count(*) FROM evidence WHERE memory_id=?", (record_id,)
            ).fetchone()[0]
            return {"record": item, "sources": sources, "source_count": count}

    def record_usage(self, task, success, usage=None, error=""):
        def read(k):
            v = getattr(usage, k, None)
            return v if type(v) is int and v >= 0 else None

        with self.tx() as db:
            db.execute(
                "INSERT INTO usage(task,at,success,input_tokens,cache_tokens,output_tokens,error) VALUES(?,?,?,?,?,?,?)",
                (
                    task,
                    stamp(),
                    int(success),
                    read("input"),
                    read("input_cached"),
                    read("output"),
                    error[:160],
                ),
            )

    def status(self):
        with self.lock:
            return {
                "messages": self.db.execute(
                    "SELECT count(*) FROM messages WHERE blocked=0"
                ).fetchone()[0],
                "queued": self.db.execute(
                    "SELECT count(*) FROM messages WHERE blocked=0 AND processed=0 AND eligible=1"
                ).fetchone()[0],
                "vectors": self.db.execute(
                    "SELECT count(*) FROM memory_vectors"
                ).fetchone()[0],
                "pending": self.db.execute(
                    "SELECT count(*) FROM messages WHERE blocked=0 AND processed=0"
                ).fetchone()[0],
                "memories": [
                    dict(r)
                    for r in self.db.execute(
                        "SELECT layer,state,count(*) AS count FROM memories GROUP BY layer,state"
                    )
                ],
                "usage": dict(
                    self.db.execute(
                        "SELECT count(*) AS calls,sum(input_tokens) AS input_tokens,sum(cache_tokens) AS cached_input_tokens,sum(output_tokens) AS output_tokens FROM usage"
                    ).fetchone()
                ),
                "last_jobs": [
                    dict(r)
                    for r in self.db.execute(
                        "SELECT task,max(finished) AS last_finished FROM jobs GROUP BY task"
                    )
                ],
            }

    def close(self):
        with self.lock:
            self.db.close()
