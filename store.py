"""Small, source-backed shared memory store. No host or model dependencies."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import re
import sqlite3
import threading
from zoneinfo import ZoneInfo

SH = ZoneInfo('Asia/Shanghai')
UTC = timezone.utc
KINDS = {'temporary', 'event', 'preference', 'fact', 'agreement', 'experience'}


def stamp(now=None):
    return (now or datetime.now(UTC)).astimezone(UTC).isoformat()


def terms(text):
    """Unicode word tokens plus Chinese bigrams; works without extra packages."""
    words = re.findall(r'[a-z0-9_]{2,}|[\u3400-\u9fff]+', text.lower())
    result = []
    for word in words:
        if re.fullmatch(r'[\u3400-\u9fff]+', word):
            result.extend(word[i:i+2] for i in range(len(word)-1))
            if len(word) == 1:
                result.append(word)
        else:
            result.append(word)
    return list(dict.fromkeys(result))[:80]


def digest(text):
    return sha256(re.sub(r'\s+', '', text).lower().encode()).hexdigest()


def stated_date(quote, occurred):
    """Resolve only explicit dates or simple future date words from an original quote."""
    local=datetime.fromisoformat(occurred).astimezone(SH)
    match=re.search(r'(20\d\d)[年/.-](\d{1,2})[月/.-](\d{1,2})日?',quote)
    try:
        if match:return local.replace(year=int(match[1]),month=int(match[2]),day=int(match[3]),hour=0,minute=0,second=0,microsecond=0)
        for word,delta in [('大后天',3),('后天',2),('明天',1),('今天',0)]:
            if word in quote:return (local+timedelta(days=delta)).replace(hour=0,minute=0,second=0,microsecond=0)
        match=re.search(r'(下周|这周|本周|周|星期)([一二三四五六日天])',quote)
        if match:
            weekday='一二三四五六日'.index(match[2].replace('天','日'))
            base=local-timedelta(days=local.weekday())
            if match[1]=='下周':base+=timedelta(days=7)
            elif match[1] in ('周','星期') and weekday<local.weekday():base+=timedelta(days=7)
            return (base+timedelta(days=weekday)).replace(hour=0,minute=0,second=0,microsecond=0)
    except ValueError:
        return None
    return None


class Store:
    def __init__(self, path):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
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
        ''')
        self.db.commit()

    @contextmanager
    def tx(self):
        with self.lock:
            try:
                self.db.execute('BEGIN IMMEDIATE')
                yield self.db
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def revision(self):
        with self.lock:
            return int(self.db.execute("SELECT value FROM meta WHERE key='revision'").fetchone()[0])

    def bump(self):
        self.db.execute("UPDATE meta SET value=CAST(value AS INTEGER)+1 WHERE key='revision'")

    def capture(self, event_key, role, subject, name, session, content, now=None):
        if not content.strip():
            return None
        if len(content)>3000:
            first=None
            for i in range(0,len(content),3000):
                source=self.capture(event_key+':chunk:'+str(i//3000),role,subject,name,session,content[i:i+3000],now)
                first=first or source
            return first
        with self.tx() as db:
            cur = db.execute('INSERT OR IGNORE INTO messages(event_key,role,subject,name,session,occurred,content) VALUES(?,?,?,?,?,?,?)',
                             (event_key, role, subject, name, session, stamp(now), content[:12000]))
            if cur.rowcount:
                db.execute('INSERT INTO message_fts(rowid,tokens) VALUES(?,?)', (cur.lastrowid, ' '.join(terms(content))))
            row = db.execute('SELECT id FROM messages WHERE event_key=?', (event_key,)).fetchone()
            return row[0]

    def pending(self, task, cutoff, char_limit=12000):
        with self.lock:
            if task == 'daily':
                rows = self.db.execute('SELECT * FROM messages WHERE processed=0 AND blocked=0 AND occurred<? ORDER BY occurred,id LIMIT 100', (stamp(cutoff),)).fetchall()
            else:
                subjects=[r[0] for r in self.db.execute("SELECT DISTINCT subject FROM memories WHERE layer='mid' AND state='active' AND weekly=0 AND created<? LIMIT 20",(stamp(cutoff),))]
                if not subjects:return [],self.revision()
                marks=','.join('?' for _ in subjects)
                rows = self.db.execute(f"SELECT * FROM memories WHERE layer='mid' AND state='active' AND created<? AND subject IN ({marks}) ORDER BY weekly,created,id LIMIT 60", (stamp(cutoff),*subjects)).fetchall()
            result, chars = [], 0
            for row in rows:
                item = dict(row)
                if task == 'weekly':
                    item['evidence'] = [dict(r) for r in self.db.execute('SELECT m.id,m.role,m.subject,m.name,m.occurred,e.quote FROM evidence e JOIN messages m ON m.id=e.message_id WHERE e.memory_id=? AND m.blocked=0 ORDER BY m.occurred DESC LIMIT 4', (row['id'],))]
                    if not item['evidence']:
                        continue
                size = len(json.dumps(item, ensure_ascii=False))
                if result and chars + size > char_limit:
                    break
                # Preserve original source in DB; limit only the summarizer view.
                if size > char_limit:
                    if task == 'daily':
                        item['content'] = item['content'][:max(100, char_limit-1800)]
                    else:
                        item['evidence'] = item['evidence'][:3]
                        for e in item['evidence']:
                            e['quote'] = e['quote'][:400]
                result.append(item)
                chars += len(json.dumps(item, ensure_ascii=False))
            return result, self.revision()

    def _put(self, layer, subject, content, kind, slot, evidence, now, *, pinned=False, explicit=False, due=None):
        fp = digest(subject+'|'+content)
        if explicit:
            self.db.execute('DELETE FROM tombstones WHERE fingerprint=?',(fp,))
        if self.db.execute('SELECT 1 FROM tombstones WHERE fingerprint=?', (fp,)).fetchone() and not explicit:
            return None
        # Only new source evidence can refresh a memory, never a retrieval.
        existing = self.db.execute("SELECT * FROM memories WHERE fingerprint=? AND layer=? AND state='active'", (fp,layer)).fetchone()
        if existing:
            old_ids = {r[0] for r in self.db.execute('SELECT message_id FROM evidence WHERE memory_id=?', (existing['id'],))}
            if set(evidence) <= old_ids:
                return existing['id']
        confirmed = max((self.db.execute('SELECT occurred FROM messages WHERE id=?', (i,)).fetchone()[0] for i in evidence), default=stamp(now))
        days = 7 if kind == 'temporary' else 90 if kind == 'experience' else 30
        if layer == 'long':
            fade_days, days = (365,730) if kind == 'experience' else (180,365)
        else:
            fade_days = days
        base = datetime.fromisoformat(confirmed)
        expires = None if pinned or kind == 'agreement' else stamp(base+timedelta(days=days))
        fade = None if pinned or kind == 'agreement' else stamp(base+timedelta(days=fade_days))
        if due is not None and not pinned:
            expires=stamp(due+timedelta(days=8))
            fade=expires
        correction=any(re.search(r'不再|改成|改为|记错|纠正|不是.*而是|其实|以后叫|现在喜欢|现在不喜欢',q) for q in evidence.values())
        if slot and correction:
            # A slot is local to a subject and a layer. Never overwrite a newer fact.
            conflicts = self.db.execute("SELECT id,confirmed FROM memories WHERE subject=? AND slot=? AND layer=? AND state='active' AND fingerprint<>?", (subject,slot,layer,fp)).fetchall()
            if any(r['confirmed'] > confirmed for r in conflicts):
                return None
            for r in conflicts:
                self._invalidate(r['id'], 'superseded', block_sources=False)
        if existing:
            mid = existing['id']
            self.db.execute('UPDATE memories SET confirmed=?,expires=?,fade=?,pinned=MAX(pinned,?),weekly=0 WHERE id=?', (confirmed,expires,fade,int(pinned),mid))
        else:
            cur = self.db.execute('INSERT INTO memories(layer,subject,content,kind,slot,created,confirmed,expires,fade,pinned,fingerprint) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                                  (layer,subject,content,kind,slot,stamp(now),confirmed,expires,fade,int(pinned),fp))
            mid = cur.lastrowid
            self.db.execute('INSERT INTO memory_fts(rowid,tokens) VALUES(?,?)', (mid,' '.join(terms(content+' '+subject))))
        for source, quote in evidence.items():
            self.db.execute('INSERT OR IGNORE INTO evidence VALUES(?,?,?)', (mid,source,quote))
        return mid

    def commit_batch(self, task, rows, proposals, revision, now=None):
        now = now or datetime.now(UTC)
        ids = [r['id'] for r in rows]
        versioned=[(r['id'],r.get('confirmed',''),[(e['id'],e['quote']) for e in r.get('evidence',[])]) for r in rows]
        key = task+':'+digest(json.dumps(versioned,ensure_ascii=False))
        with self.tx() as db:
            if self.revision() != revision:
                raise ValueError('记忆已被修改，本批次下次重新整理')
            if db.execute('SELECT 1 FROM jobs WHERE job_key=?', (key,)).fetchone():
                return 0
            available = {r['id']:r for r in rows}
            inserted = 0
            for proposal in proposals[:24]:
                if not isinstance(proposal,dict):
                    continue
                content = str(proposal.get('content','')).strip()
                subject = str(proposal.get('subject','')).strip()
                kind = proposal.get('kind','fact')
                refs = proposal.get('evidence',[])
                if not content or len(content)>600 or not subject or kind not in KINDS or not isinstance(refs,list):
                    continue
                if subject=='bot' and kind not in ('preference','agreement'):
                    continue
                evidence = {}
                allowed = {}
                if task == 'daily':
                    allowed = available
                else:
                    parents = proposal.get('memory_ids',[])
                    if not isinstance(parents,list) or not parents or any(type(i) is not int or i not in available for i in parents):
                        continue
                    if any(available[i]['subject']!=subject for i in parents):
                        continue
                    for i in parents:
                        for e in available[i]['evidence']:
                            allowed[e['id']] = {**e,'content':e['quote']}
                valid = True
                for ref in refs:
                    if not isinstance(ref,dict) or type(ref.get('id')) is not int:
                        valid=False;break
                    source = allowed.get(ref['id'])
                    quote = ref.get('quote','')
                    if not source or not isinstance(quote,str) or len(quote.strip())<2 or quote not in source['content']:
                        valid=False;break
                    # User facts can only be supported by that user's words.
                    if subject != 'bot' and (source['role']!='user' or source['subject']!=subject):
                        valid=False;break
                    evidence[ref['id']] = quote
                if not valid or not evidence:
                    continue
                if task=='weekly':
                    days = {datetime.fromisoformat(db.execute('SELECT occurred FROM messages WHERE id=?',(i,)).fetchone()[0]).astimezone(SH).date() for i in evidence}
                    # One-time explicit facts may be promoted; ordinary patterns need two dates.
                    if len(days)<2 and not any(re.search(r'记住|不要叫|不许叫|过敏|生日|名字|叫我',q) for q in evidence.values()) and kind!='experience':
                        continue
                due=None
                due_text=proposal.get('due_date')
                if kind in ('event','agreement') and isinstance(due_text,str):
                    for source,quote in evidence.items():
                        anchored=stated_date(quote,db.execute('SELECT occurred FROM messages WHERE id=?',(source,)).fetchone()[0])
                        if anchored and anchored.date().isoformat()==due_text:
                            due=anchored;break
                mid = self._put('mid' if task=='daily' else 'long',subject,content,kind,
                                str(proposal.get('slot',''))[:80],evidence,now,due=due)
                if mid:
                    inserted+=1
                    if task=='weekly':
                        for parent in proposal['memory_ids']:
                            db.execute('INSERT OR IGNORE INTO lineage VALUES(?,?)',(parent,mid))
            if proposals and not inserted:
                raise ValueError('本批提炼没有可核对的有效证据，原始记录等待重试')
            table,field = ('messages','processed') if task=='daily' else ('memories','weekly')
            db.executemany(f'UPDATE {table} SET {field}=1 WHERE id=?',[(i,) for i in ids])
            db.execute('INSERT INTO jobs VALUES(?,?,?,?)',(key,task,stamp(now),json.dumps(ids)))
            self.bump()
            return inserted

    def _invalidate(self, memory_id, state, block_sources):
        queue,seen=[memory_id],set()
        while queue:
            mid=queue.pop()
            if mid in seen:continue
            seen.add(mid)
            row=self.db.execute('SELECT fingerprint FROM memories WHERE id=?',(mid,)).fetchone()
            if not row:continue
            self.db.execute('UPDATE memories SET state=? WHERE id=?',(state,mid))
            if block_sources:
                self.db.execute('INSERT OR IGNORE INTO tombstones VALUES(?,?)',(row[0],stamp()))
            queue.extend(r[0] for r in self.db.execute('SELECT child FROM lineage WHERE parent=?',(mid,)))
            queue.extend(r[0] for r in self.db.execute('SELECT parent FROM lineage WHERE child=?',(mid,)))
            if block_sources:
                sources=[r[0] for r in self.db.execute('SELECT message_id FROM evidence WHERE memory_id=?',(mid,))]
                for source in sources:
                    self.db.execute("UPDATE messages SET blocked=1,content='[已忘记]' WHERE id=?",(source,))
                    self.db.execute('DELETE FROM message_fts WHERE rowid=?',(source,))
                    queue.extend(r[0] for r in self.db.execute('SELECT memory_id FROM evidence WHERE message_id=?',(source,)))
        if block_sources and seen:
            self.db.executemany('DELETE FROM evidence WHERE memory_id=?',[(i,) for i in seen])

    def manual(self, subject, content, source_id, *, kind='fact', pinned=False, replace_id=None, now=None):
        with self.tx():
            if replace_id is not None:
                row=self.db.execute('SELECT subject,pinned,kind FROM memories WHERE id=?',(replace_id,)).fetchone()
                if not row:raise ValueError('记忆编号不存在')
                subject=row[0]
                pinned=bool(row['pinned'])
                kind=row['kind']
                self._invalidate(replace_id,'superseded',True)
            mid=self._put('long',subject,content[:600],kind,'', {source_id:content[:600]},now or datetime.now(UTC),pinned=pinned,explicit=True)
            self.db.execute('UPDATE messages SET processed=1 WHERE id=?',(source_id,))
            self.db.execute('INSERT INTO audit(at,action,memory_id) VALUES(?,?,?)',(stamp(now),'edit' if replace_id else 'remember',mid))
            self.bump()
            return mid

    def forget(self, mid):
        with self.tx():
            if not self.db.execute('SELECT 1 FROM memories WHERE id=?',(mid,)).fetchone():
                raise ValueError('记忆编号不存在')
            self._invalidate(mid,'forgotten',True)
            self.db.execute('INSERT INTO audit(at,action,memory_id) VALUES(?,?,?)',(stamp(),'forget',mid))
            self.bump()

    def maintain(self, now=None):
        now=now or datetime.now(UTC)
        with self.tx() as db:
            n=db.execute("UPDATE memories SET state='archived' WHERE state='active' AND pinned=0 AND expires IS NOT NULL AND expires<?",(stamp(now),)).rowcount
            # Unreferenced original messages only; no old-plugin import.
            db.execute('DELETE FROM message_fts WHERE rowid IN (SELECT id FROM messages WHERE processed=1 AND occurred<? AND id NOT IN (SELECT message_id FROM evidence))',(stamp(now-timedelta(days=90)),))
            db.execute('DELETE FROM messages WHERE processed=1 AND occurred<? AND id NOT IN (SELECT message_id FROM evidence)',(stamp(now-timedelta(days=90)),))
            if n:self.bump()

    def search(self, query, *, limit=6, historical=False, raw=False, now=None):
        now=now or datetime.now(UTC)
        query_terms=terms(query)
        if not query_terms:return []
        expression=' OR '.join('"'+t+'"' for t in query_terms)
        with self.lock:
            if raw:
                rows=self.db.execute('SELECT m.*,bm25(message_fts) AS rank FROM message_fts JOIN messages m ON m.id=message_fts.rowid WHERE message_fts MATCH ? AND m.blocked=0 ORDER BY rank LIMIT ?', (expression,min(limit,10))).fetchall()
                return [dict(r) for r in rows]
            states="('active','archived')" if historical else "('active')"
            rows=self.db.execute(f'SELECT m.*,bm25(memory_fts) AS rank FROM memory_fts JOIN memories m ON m.id=memory_fts.rowid WHERE memory_fts MATCH ? AND m.state IN {states} ORDER BY rank LIMIT 80',(expression,)).fetchall()
            scored=[]
            for r in rows:
                if not historical and r['expires'] and r['expires']<stamp(now):continue
                age=max(0,(now-datetime.fromisoformat(r['confirmed'])).total_seconds()/86400)
                faded_days=max(0,(now-datetime.fromisoformat(r['fade'])).total_seconds()/86400) if r['fade'] else 0
                score=-r['rank']*max(.2,math.exp(-faded_days/90))
                score+=.001/(1+age/30)+(.0001 if r['layer']=='long' else 0)
                item=dict(r);item['sources']=[dict(e) for e in self.db.execute('SELECT m.id,m.name,m.subject,m.session,m.occurred,e.quote FROM evidence e JOIN messages m ON m.id=e.message_id WHERE e.memory_id=? AND m.blocked=0 LIMIT 4',(r['id'],))]
                scored.append((score,item))
            scored.sort(key=lambda p:p[0],reverse=True)
            result,seen=[],set()
            for _,item in scored:
                if item['fingerprint'] in seen:continue
                seen.add(item['fingerprint']);result.append(item)
                if len(result)>=limit:break
            return result

    def core(self, subject, now=None):
        with self.lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM memories WHERE subject=? AND layer='long' AND state='active' AND (pinned=1 OR slot IN ('称呼','姓名','name','address','称呼边界')) AND (expires IS NULL OR expires>=?) ORDER BY pinned DESC,confirmed DESC LIMIT 2",(subject,stamp(now)))]

    def record_usage(self, task, success, usage=None, error=''):
        def read(k):
            v=getattr(usage,k,None)
            return v if type(v) is int and v>=0 else None
        with self.tx() as db:
            db.execute('INSERT INTO usage(task,at,success,input_tokens,cache_tokens,output_tokens,error) VALUES(?,?,?,?,?,?,?)',(task,stamp(),int(success),read('input'),read('input_cached'),read('output'),error[:160]))

    def status(self):
        with self.lock:
            return {'messages':self.db.execute('SELECT count(*) FROM messages WHERE blocked=0').fetchone()[0],
                    'pending':self.db.execute('SELECT count(*) FROM messages WHERE blocked=0 AND processed=0').fetchone()[0],
                    'memories':[dict(r) for r in self.db.execute('SELECT layer,state,count(*) AS count FROM memories GROUP BY layer,state')],
                    'usage':dict(self.db.execute('SELECT count(*) AS calls,sum(input_tokens) AS input_tokens,sum(cache_tokens) AS cached_input_tokens,sum(output_tokens) AS output_tokens FROM usage').fetchone()),
                    'last_jobs':[dict(r) for r in self.db.execute('SELECT task,max(finished) AS last_finished FROM jobs GROUP BY task')]}

    def close(self):
        with self.lock:self.db.close()
