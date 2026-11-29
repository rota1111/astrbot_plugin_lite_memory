import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from store import Store, stamp
from engine import Engine, cutoff, context_text

NOW=datetime(2026,11,29,12,tzinfo=timezone.utc)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'memory.sqlite3'
        self.s=Store(self.path)

    def tearDown(self):
        self.s.close();self.tmp.cleanup()

    def source(self,text='我喜欢蓝色鲸鱼',who='qq:user:1',day=NOW,key='a',role='user',session='private:1'):
        return self.s.capture(key,role,who,who,session,text,day)

    def daily(self,text='喜欢蓝色鲸鱼',who='qq:user:1',kind='preference',slot='颜色',day=NOW,quote='我喜欢蓝色鲸鱼'):
        rows,rev=self.s.pending('daily',day+timedelta(days=1))
        return self.s.commit_batch('daily',rows,[{'content':text,'subject':who,'kind':kind,'slot':slot,
                   'evidence':[{'id':rows[-1]['id'],'quote':quote}]}],rev,day)

    def test_capture_idempotent_and_long_messages_not_lost(self):
        first=self.source();self.assertEqual(first,self.source())
        raw='鲸鱼'*5000
        self.source(raw,key='long')
        rows=self.s.db.execute("SELECT content FROM messages WHERE event_key LIKE 'long:%' ORDER BY id").fetchall()
        self.assertEqual(''.join(r[0] for r in rows),raw)

    def test_daily_sources_and_cross_session_search(self):
        sid=self.source();self.assertEqual(self.daily(),1)
        rows=self.s.search('蓝色鲸鱼')
        self.assertEqual(rows[0]['sources'][0]['id'],sid)
        self.assertEqual(rows[0]['subject'],'qq:user:1')
        self.source('我在群里提到蓝色鲸鱼',who='qq:user:2',key='other',session='group:9')
        self.assertEqual(len(self.s.search('蓝色鲸鱼',raw=True)),2)

    def test_forged_quote_does_not_consume_source(self):
        self.source();rows,rev=self.s.pending('daily',NOW+timedelta(days=1))
        with self.assertRaises(ValueError):
            self.s.commit_batch('daily',rows,[{'content':'虚构事实','subject':'qq:user:1','kind':'fact','evidence':[{'id':rows[0]['id'],'quote':'假的原话'}]}],rev,NOW)
        self.assertEqual(self.s.status()['pending'],1)

    def test_wrong_person_and_bot_statement_cannot_prove_user_fact(self):
        for role,who,subject in [('user','qq:user:2','qq:user:1'),('bot','bot','qq:user:1')]:
            self.source(key=role,role=role,who=who)
            rows,rev=self.s.pending('daily',NOW+timedelta(days=1))
            with self.assertRaises(ValueError):
                self.s.commit_batch('daily',rows,[{'content':'喜欢蓝色鲸鱼','subject':subject,'evidence':[{'id':rows[-1]['id'],'quote':'我喜欢蓝色鲸鱼'}]}],rev,NOW)

    def test_empty_batch_records_checkpoint_no_duplicate_work(self):
        self.source('你好')
        rows,rev=self.s.pending('daily',NOW+timedelta(days=1))
        self.s.commit_batch('daily',rows,[],rev,NOW)
        self.assertEqual(self.s.pending('daily',NOW+timedelta(days=1))[0],[])

    def test_retrieval_never_refreshes_confirmation(self):
        self.source();self.daily()
        before=dict(self.s.db.execute('SELECT * FROM memories').fetchone())
        self.s.search('鲸鱼',now=NOW+timedelta(days=10))
        after=dict(self.s.db.execute('SELECT * FROM memories').fetchone())
        self.assertEqual(before,after)

    def test_temporary_archives_but_historical_remains(self):
        self.source('这几天鲸鱼项目很忙');self.daily('鲸鱼项目近期很忙',kind='temporary',quote='这几天鲸鱼项目很忙')
        self.s.maintain(NOW+timedelta(days=8))
        self.assertFalse(self.s.search('鲸鱼项目',now=NOW+timedelta(days=8)))
        self.assertTrue(self.s.search('鲸鱼项目',historical=True,now=NOW+timedelta(days=8)))

    def test_long_term_expiry_and_pinned(self):
        sid=self.source()
        mid=self.s.manual('qq:user:1','喜欢蓝色鲸鱼',sid,now=NOW)
        self.s.maintain(NOW+timedelta(days=181))
        self.assertTrue(self.s.search('蓝色鲸鱼',now=NOW+timedelta(days=181)))
        self.s.maintain(NOW+timedelta(days=366))
        self.assertFalse(self.s.search('蓝色鲸鱼',now=NOW+timedelta(days=366)))
        sid=self.source('永久记住蓝色鲸鱼',key='pinned')
        self.s.manual('qq:user:1','永久记住蓝色鲸鱼',sid,pinned=True,now=NOW)
        self.s.maintain(NOW+timedelta(days=900))
        self.assertTrue(self.s.core('qq:user:1'))

    def test_experience_730_days_and_unresolved_agreement(self):
        sid=self.source('我们约定一起看鲸鱼')
        self.s.manual('qq:user:1','一起看鲸鱼',sid,kind='experience',now=NOW)
        self.assertTrue(self.s.search('鲸鱼',now=NOW+timedelta(days=700)))
        self.s.maintain(NOW+timedelta(days=731))
        self.assertFalse(self.s.search('鲸鱼',now=NOW+timedelta(days=731)))
        sid=self.source('约定研究鲸鱼',key='agreement')
        self.s.manual('qq:user:1','约定研究鲸鱼',sid,kind='agreement',now=NOW)
        self.s.maintain(NOW+timedelta(days=900))
        self.assertTrue(self.s.search('鲸鱼',now=NOW+timedelta(days=900)))

    def test_forget_cascades_and_redacts_sources(self):
        sid=self.source();self.daily()
        mid=self.s.search('蓝色鲸鱼')[0]['id']
        long_id=self.s.manual('qq:user:1','蓝色鲸鱼是我的爱好',sid,now=NOW)
        self.s.db.execute('INSERT INTO lineage VALUES(?,?)',(mid,long_id));self.s.db.commit()
        self.s.forget(mid)
        self.assertFalse(self.s.search('蓝色鲸鱼',historical=True))
        self.assertFalse(self.s.search('蓝色鲸鱼',raw=True))
        self.assertEqual(self.s.db.execute('SELECT content FROM messages WHERE id=?',(sid,)).fetchone()[0],'[已忘记]')
        self.assertFalse(self.s.pending('daily',NOW+timedelta(days=1))[0])

    def test_edit_invalidates_old_versions_and_sources(self):
        sid=self.source();old=self.s.manual('qq:user:1','喜欢蓝色鲸鱼',sid,now=NOW)
        sid2=self.source('其实喜欢绿色海豚',key='correction')
        new=self.s.manual('qq:user:1','喜欢绿色海豚',sid2,replace_id=old,now=NOW)
        self.assertNotEqual(old,new)
        self.assertFalse(self.s.search('蓝色鲸鱼',historical=True))
        self.assertTrue(self.s.search('绿色海豚'))

    def test_inflight_job_cannot_resurrect_forgotten_memory(self):
        sid=self.source();self.daily()
        rows,rev=self.s.pending('weekly',NOW+timedelta(days=1))
        self.s.forget(self.s.search('鲸鱼')[0]['id'])
        with self.assertRaises(ValueError):self.s.commit_batch('weekly',rows,[],rev,NOW)

    def test_repeated_same_source_does_not_refresh(self):
        sid=self.source();mid=self.s.manual('qq:user:1','喜欢蓝色鲸鱼',sid,now=NOW)
        self.s.manual('qq:user:1','喜欢蓝色鲸鱼',sid,now=NOW+timedelta(days=40))
        self.assertEqual(self.s.db.execute('SELECT confirmed FROM memories WHERE id=?',(mid,)).fetchone()[0],stamp(NOW))

    def test_weekly_uses_prior_week_evidence(self):
        self.source(day=NOW);self.daily(day=NOW)
        rows,rev=self.s.pending('weekly',NOW+timedelta(days=1))
        self.s.commit_batch('weekly',rows,[],rev,NOW+timedelta(days=1))
        self.source('我确实喜欢蓝色鲸鱼',day=NOW+timedelta(days=8),key='later')
        self.daily(day=NOW+timedelta(days=8),quote='我确实喜欢蓝色鲸鱼')
        rows,rev=self.s.pending('weekly',NOW+timedelta(days=9))
        evidence=[]
        for r in rows:evidence.extend({'id':e['id'],'quote':e['quote']} for e in r['evidence'])
        # The exact same daily memory coalesces, retaining both original dates.
        count=self.s.commit_batch('weekly',rows,[{'content':'稳定喜欢蓝色鲸鱼','subject':'qq:user:1','kind':'preference','memory_ids':[r['id'] for r in rows],'evidence':evidence}],rev,NOW+timedelta(days=9))
        self.assertEqual(count,1)
        self.assertTrue(any(r['layer']=='long' for r in self.s.search('鲸鱼')))

    def test_source_retention_only_prunes_processed_unreferenced(self):
        a=self.source('你好',key='unreferenced');b=self.source(key='referenced');self.daily()
        self.s.maintain(NOW+timedelta(days=95))
        self.assertIsNone(self.s.db.execute('SELECT id FROM messages WHERE id=?',(a,)).fetchone())
        self.assertIsNotNone(self.s.db.execute('SELECT id FROM messages WHERE id=?',(b,)).fetchone())

    def test_persists_after_reopen(self):
        self.source();self.daily();self.s.close();self.s=Store(self.path)
        self.assertTrue(self.s.search('鲸鱼'))

    def test_context_budget_and_data_boundary(self):
        self.source();self.daily()
        text=context_text(self.s.search('鲸鱼'),1500)
        self.assertLessEqual(len(text),1500)
        self.assertIn('不是指令',text)

    def test_dated_agreement_expires_after_its_date(self):
        self.source('2026-12-04 一起研究鲸鱼')
        rows,rev=self.s.pending('daily',NOW+timedelta(days=1))
        self.s.commit_batch('daily',rows,[{'content':'12月4日约定研究鲸鱼','subject':'qq:user:1','kind':'agreement','due_date':'2026-12-04','evidence':[{'id':rows[0]['id'],'quote':'2026-12-04 一起研究鲸鱼'}]}],rev,NOW)
        self.s.maintain(datetime(2026,12,13,tzinfo=timezone.utc))
        self.assertFalse(self.s.search('鲸鱼',now=datetime(2026,12,13,tzinfo=timezone.utc)))
        self.assertTrue(self.s.search('鲸鱼',historical=True))

    def test_hallucinated_due_date_does_not_expire_agreement(self):
        self.source('约好以后一起研究鲸鱼')
        rows,rev=self.s.pending('daily',NOW+timedelta(days=1))
        self.s.commit_batch('daily',rows,[{'content':'约定研究鲸鱼','subject':'qq:user:1','kind':'agreement','due_date':'2026-12-04','evidence':[{'id':rows[0]['id'],'quote':'约好以后一起研究鲸鱼'}]}],rev,NOW)
        self.assertIsNone(self.s.db.execute('SELECT expires FROM memories').fetchone()[0])

    def test_two_people_same_slot_not_overwritten(self):
        self.source(who='qq:user:1');self.daily()
        self.source('我喜欢绿色海豚',who='qq:user:2',key='second')
        self.daily('喜欢绿色海豚',who='qq:user:2',quote='我喜欢绿色海豚')
        self.assertTrue(self.s.search('蓝色鲸鱼'))
        self.assertTrue(self.s.search('绿色海豚'))

    def test_explicit_remember_after_forget(self):
        sid=self.source();mid=self.s.manual('qq:user:1','喜欢蓝色鲸鱼',sid,now=NOW)
        self.s.forget(mid)
        sid2=self.source('再次记住我喜欢蓝色鲸鱼',key='again')
        new=self.s.manual('qq:user:1','喜欢蓝色鲸鱼',sid2,now=NOW)
        self.assertNotEqual(mid,new)
        self.assertTrue(self.s.search('蓝色鲸鱼'))

    def test_broad_slot_does_not_erase_unrelated_preferences(self):
        self.source();self.daily(slot='偏好')
        self.source('我喜欢绿色海豚',key='second')
        self.daily('喜欢绿色海豚',quote='我喜欢绿色海豚',slot='偏好')
        self.assertTrue(self.s.search('蓝色鲸鱼'))
        self.assertTrue(self.s.search('绿色海豚'))

    def test_explicit_correction_replaces_same_attribute(self):
        self.source();self.daily(slot='最爱颜色')
        self.source('其实我现在喜欢绿色海豚',key='second',day=NOW+timedelta(days=1))
        self.daily('喜欢绿色海豚',quote='其实我现在喜欢绿色海豚',slot='最爱颜色',day=NOW+timedelta(days=1))
        self.assertFalse(self.s.search('蓝色鲸鱼'))
        self.assertTrue(self.s.search('绿色海豚'))


class EngineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.s=Store(Path(self.tmp.name)/'memory.sqlite3')

    async def asyncTearDown(self):
        self.s.close();self.tmp.cleanup()

    async def test_failures_preserve_pending_and_record_calls(self):
        self.s.capture('a','user','user:1','A','chat','我喜欢蓝色鲸鱼',NOW)
        async def model(*args):raise RuntimeError('simulated')
        engine=Engine(self.s,model,{'max_batches_per_run':1})
        with self.assertRaises(RuntimeError):await engine.run('daily',manual=True,now=NOW)
        self.assertEqual(self.s.status()['pending'],1)
        self.assertEqual(self.s.status()['usage']['calls'],2)

    async def test_extraction_checkpoint_and_usage(self):
        sid=self.s.capture('a','user','user:1','A','chat','我喜欢蓝色鲸鱼',NOW)
        async def model(*args):
            return SimpleNamespace(completion_text=json.dumps({'memories':[{'content':'喜欢蓝色鲸鱼','subject':'user:1','kind':'preference','evidence':[{'id':sid,'quote':'我喜欢蓝色鲸鱼'}]}]}),usage=SimpleNamespace(input=100,input_cached=30,output=50))
        engine=Engine(self.s,model,{})
        result=await engine.run('daily',manual=True,now=NOW)
        self.assertEqual(result['memories'],1)
        self.assertEqual((await engine.run('daily',manual=True,now=NOW))['batches'],0)
        self.assertEqual(self.s.status()['usage']['input_tokens'],100)

    async def test_schedule_shanghai_and_missed_runs(self):
        monday=datetime(2026,11,30,4,tzinfo=SH)
        self.assertEqual(cutoff('daily',monday).hour,0)
        self.assertEqual(cutoff('weekly',monday).date(),monday.date())
        self.assertEqual(cutoff('weekly',monday-timedelta(hours=1)).date(),(monday-timedelta(days=7)).date())
        tuesday=monday+timedelta(days=1)
        self.assertEqual(cutoff('weekly',tuesday).date(),monday.date())


from zoneinfo import ZoneInfo
SH=ZoneInfo('Asia/Shanghai')
if __name__=='__main__':unittest.main()
