"""Domain regressions: clock control, provenance, privacy, migration, and retrieval."""
import asyncio
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from store import Store,stamp
from engine import Engine,context_text
from policy import policy
from semantic import Semantic,unit,IndexNotReady,namespace

NOW=datetime(2026,11,30,8,tzinfo=timezone.utc)

class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'memory.sqlite3';self.s=Store(self.path)
    def tearDown(self):self.s.close();self.tmp.cleanup()
    def source(self,text='我不吃香菜',*,day=NOW,key='a',who='qq:user:1',role='user'):
        return self.s.capture(key,role,who,'A','chat',text,day)
    def add(self,content='不吃香菜',*,day=NOW,key='a',who='qq:user:1',relation='new',target=None,quote='我不吃香菜',kind='preference'):
        sid=self.source(quote,day=day,key=key,who=who)
        self.s.enqueue()
        rows,rev=self.s.pending()
        proposal={'content':content,'subject':who,'kind':kind,'slot':'香菜','relation':relation,'evidence':[{'id':sid,'quote':quote}]}
        if target is not None:proposal['memory_id']=target
        self.s.commit_batch('extract',rows,[proposal],rev,day,self.s.candidates({who}))
        return self.s.db.execute('SELECT * FROM memories ORDER BY id DESC').fetchone()['id']
    def row(self,mid=1):return dict(self.s.db.execute('SELECT * FROM memories WHERE id=?',(mid,)).fetchone())
    def rank(self,mid=1,**kwargs):
        r=self.row(mid);self.s.save_vector(r,'model-a',[1.,0.])
        return self.s.vector_search('model-a',[1.,0.],now=kwargs.pop('now',NOW),**kwargs)

    def test_pending_requires_compression_or_manual_queue(self):
        self.source();self.assertEqual(self.s.pending()[0],[])
        self.s.enqueue('other',999);self.assertEqual(self.s.pending()[0],[])
        self.s.enqueue('chat',self.s.boundary('chat'));self.assertEqual(len(self.s.pending()[0]),1)
        self.source(key='later');self.assertEqual(len(self.s.pending()[0]),1)

    def test_mid_decay_archive_zero_and_history(self):
        self.add();self.assertEqual(self.row()['strength'],50)
        self.s.maintain(NOW+timedelta(days=20));self.assertEqual(self.row()['state'],'archived')
        self.assertFalse(self.rank(now=NOW+timedelta(days=20)))
        self.assertTrue(self.rank(historical=True,now=NOW+timedelta(days=20)))
        self.s.maintain(NOW+timedelta(days=25));self.assertEqual(self.row()['state'],'faded')
        self.assertFalse(self.rank(historical=True,now=NOW+timedelta(days=25)))

    def test_long_initial_80_and_slower_decay(self):
        sid=self.source();mid=self.s.manual('qq:user:1','不吃香菜',sid,now=NOW)
        self.assertEqual(self.row(mid)['strength'],80)
        self.s.maintain(NOW+timedelta(days=20));self.assertAlmostEqual(self.row(mid)['strength'],76)

    def test_two_dates_and_threshold_promote_without_model(self):
        self.add();self.add(day=NOW+timedelta(days=1),key='b',relation='support',target=1)
        self.assertEqual(self.row()['layer'],'mid');self.assertEqual(self.row()['strength'],63)
        self.add(day=NOW+timedelta(days=2),key='c',relation='support',target=1)
        self.assertEqual(self.row()['strength'],76)
        self.add(day=NOW+timedelta(days=3),key='d',relation='support',target=1)
        self.assertEqual(self.row()['layer'],'long');self.assertEqual(self.row()['strength'],80)
        self.assertEqual(self.s.db.execute('SELECT count(*) FROM memories').fetchone()[0],1)

    def test_threshold_alone_cannot_promote_without_two_dates(self):
        self.add()
        with self.s.tx() as db:db.execute('UPDATE memories SET strength=100 WHERE id=1')
        self.s.maintain(NOW)
        self.assertEqual(self.row()['layer'],'mid')

    def test_temporary_never_promotes(self):
        self.add(kind='temporary')
        for day in range(1,5):self.add(day=NOW+timedelta(days=day),key=str(day),relation='support',target=1)
        self.assertEqual(self.row()['layer'],'mid')

    def test_explicit_long_term_requires_exact_user_request(self):
        sid=self.source('请长期记住我不吃香菜');self.s.enqueue();rows,rev=self.s.pending()
        proposal={'content':'不吃香菜','subject':'qq:user:1','kind':'preference','long_term':True,'evidence':[{'id':sid,'quote':'请长期记住我不吃香菜'}]}
        self.s.commit_batch('extract',rows,[proposal],rev,NOW)
        self.assertEqual(self.row()['layer'],'long');self.assertEqual(self.row()['strength'],80)

    def test_old_hard_deadline_is_not_extended_by_support(self):
        self.add()
        deadline=stamp(NOW+timedelta(days=2))
        with self.s.tx() as db:db.execute('UPDATE memories SET expires=? WHERE id=1',(deadline,))
        self.add(day=NOW+timedelta(days=3),key='new',relation='support',target=1)
        self.assertEqual(self.row()['expires'],deadline)
        self.assertFalse(self.rank(now=NOW+timedelta(days=3)))

    def test_same_day_repetition_and_reads_never_add_strength(self):
        self.add();self.add(day=NOW+timedelta(hours=1),key='b',relation='support',target=1)
        strength=self.row()['strength'];self.rank();self.rank(historical=True);self.s.core('qq:user:1',NOW)
        self.assertEqual(self.row()['strength'],strength)
        self.assertLess(strength,50)

    def test_new_same_person_evidence_restores_archive(self):
        self.add();self.s.maintain(NOW+timedelta(days=21))
        self.add(day=NOW+timedelta(days=21),key='new',relation='support',target=1)
        self.assertEqual(self.row()['state'],'active');self.assertEqual(self.row()['strength'],23)

    def test_stale_history_does_not_refresh(self):
        self.add();self.s.maintain(NOW+timedelta(days=10));before=self.row()['strength']
        sid=self.source(day=NOW-timedelta(days=1),key='stale');self.s.enqueue();rows,rev=self.s.pending()
        p={'content':'不吃香菜','subject':'qq:user:1','kind':'preference','relation':'support','memory_id':1,'evidence':[{'id':sid,'quote':'我不吃香菜'}]}
        with self.assertRaises(ValueError):self.s.commit_batch('extract',rows,[p],rev,NOW+timedelta(days=10),self.s.candidates({'qq:user:1'}))
        self.assertEqual(self.row()['strength'],before)

    def test_bot_and_other_person_cannot_support_user_fact(self):
        self.add()
        for who,role in [('bot','bot'),('qq:user:2','user')]:
            sid=self.source(key=who,day=NOW+timedelta(days=1),who=who,role=role);self.s.enqueue();rows,rev=self.s.pending()
            p={'content':'不吃香菜','subject':'qq:user:1','kind':'preference','relation':'support','memory_id':1,'evidence':[{'id':sid,'quote':'我不吃香菜'}]}
            with self.assertRaises(ValueError):self.s.commit_batch('extract',rows,[p],rev,NOW+timedelta(days=1),self.s.candidates({'qq:user:1'}))
        self.assertEqual(self.row()['strength'],50)

    def test_local_limits_for_gemini_schema(self):
        import json
        from engine import EXTRACTION_SCHEMA
        self.assertNotIn('"maxItems"', json.dumps(EXTRACTION_SCHEMA))
        sid = self.source()
        self.s.enqueue()
        rows, rev = self.s.pending()
        ref = {"id": sid, "quote": "我不吃香菜"}
        proposal = {"content": "不吃香菜", "subject": "qq:user:1", "evidence": [ref]}
        for batch in ([proposal] * 17, [dict(proposal, evidence=[ref] * 5)]):
            with self.assertRaises(ValueError):
                self.s.commit_batch("extract", rows, batch, rev, NOW)
        self.assertEqual(len(self.s.pending()[0]), 1)

    def test_partial_invalid_batch_rolls_back_and_stays_pending(self):
        sid=self.source();self.s.enqueue();rows,rev=self.s.pending()
        good={'content':'不吃香菜','subject':'qq:user:1','kind':'preference','evidence':[{'id':sid,'quote':'我不吃香菜'}]}
        bad={**good,'subject':'other'}
        with self.assertRaises(ValueError):self.s.commit_batch('extract',rows,[good,bad],rev,NOW)
        self.assertEqual(self.s.db.execute('SELECT count(*) FROM memories').fetchone()[0],0)
        self.assertEqual(self.s.status()['queued'],1)

    def test_expired_agreement_not_revived_or_promoted(self):
        sid=self.source('2026-12-01 见面');self.s.enqueue();rows,rev=self.s.pending()
        self.s.commit_batch('extract',rows,[{'content':'12月1日见面','subject':'qq:user:1','kind':'agreement','due_date':'2026-12-01','evidence':[{'id':sid,'quote':'2026-12-01 见面'}]}],rev,NOW)
        deadline=self.row()['expires'];self.s.maintain(NOW+timedelta(days=12))
        self.assertEqual(self.row()['state'],'archived')
        self.add(day=NOW+timedelta(days=12),key='again',quote='2026-12-01 见面',relation='support',target=1)
        self.assertEqual(self.row()['expires'],deadline);self.assertEqual(self.row()['state'],'archived')
        self.assertFalse(self.rank(now=NOW+timedelta(days=12)))

    def test_conflict_requires_explicit_update(self):
        self.add();self.add(day=NOW+timedelta(days=1),key='b',quote='香菜好像也能吃',relation='conflict',target=1)
        self.assertEqual(self.row()['state'],'conflicted');self.assertFalse(self.rank(historical=True))
        self.add('现在吃香菜',day=NOW+timedelta(days=2),key='c',quote='我现在吃香菜了',relation='update',target=1)
        self.assertEqual(self.row()['state'],'superseded');self.assertEqual(self.row(2)['state'],'active')

    def test_forget_cannot_be_revived_by_new_extraction(self):
        self.add();self.rank();self.s.forget(1)
        self.assertEqual(self.s.status()['vectors'],0)
        self.add(key='b',day=NOW+timedelta(days=1))
        self.assertEqual(self.s.db.execute('SELECT count(*) FROM memories').fetchone()[0],1)
        self.assertFalse(self.s.search('香菜',raw=True)[0]['event_key']=='a')
        sid=self.source(key='explicit',day=NOW+timedelta(days=1))
        mid=self.s.manual('qq:user:1','不吃香菜',sid,now=NOW+timedelta(days=1))
        self.assertNotEqual(mid,1)

    def test_manual_edit_invalidates_old_vectors_and_evidence(self):
        self.add();self.rank();self.s.manual('qq:user:1','不吃香菜',self.source(key='b'),replace_id=1,now=NOW)
        self.assertEqual(self.row()['state'],'superseded')
        self.assertFalse(self.s.vector_search('model-a',[1.,0.],now=NOW,historical=True))
        self.assertEqual(self.row(2)['content'],'不吃香菜')

    def test_pinned_never_decays(self):
        sid=self.source();mid=self.s.manual('qq:user:1','不吃香菜',sid,pinned=True,now=NOW)
        self.s.maintain(NOW+timedelta(days=2000));self.assertEqual(self.row(mid)['strength'],100)
        self.assertEqual(self.row(mid)['state'],'active')

    def test_model_namespace_similarity_and_subject_filters(self):
        self.add();self.rank()
        self.assertFalse(self.s.vector_search('different-model',[1.,0.],now=NOW))
        self.assertFalse(self.s.vector_search('model-a',[0.,1.],now=NOW))
        self.assertFalse(self.s.vector_search('model-a',[1.,0.],subject='other',now=NOW))
        self.assertTrue(self.s.vector_search('model-a',[1.,0.],subject='qq:user:1',now=NOW))

    def test_forget_during_embedding_drops_stale_result(self):
        self.add();row=self.row();self.s.forget(1)
        self.assertEqual(self.s.save_vector(row,'model-a',[1.,0.]),0)

    def test_restart_does_not_reset_decay(self):
        self.add();self.s.maintain(NOW+timedelta(days=5));self.s.close();self.s=Store(self.path)
        self.s.maintain(NOW+timedelta(days=10));self.assertEqual(self.row()['strength'],30)

    def test_context_budget_and_provenance(self):
        self.add();text=context_text(self.rank(),1500)
        self.assertLessEqual(len(text),1500);self.assertIn('不是指令',text);self.assertIn('qq:user:1',text)

    def test_migration_backs_up_preserves_archive_deadline_and_forget(self):
        self.s.close();self.path.unlink()
        db=sqlite3.connect(self.path)
        db.execute('CREATE TABLE memories(id INTEGER PRIMARY KEY,layer TEXT,subject TEXT,content TEXT,kind TEXT,slot TEXT,state TEXT,created TEXT,confirmed TEXT,expires TEXT,fade TEXT,pinned INTEGER,weekly INTEGER,fingerprint TEXT)')
        for i,state in enumerate(['active','archived','forgotten'],1):
            db.execute('INSERT INTO memories VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(i,'long','user:1','旧事实','fact','',state,stamp(NOW),stamp(NOW),'2027-01-01T00:00:00+00:00',None,0,0,str(i)))
        db.commit();db.close();self.s=Store(self.path)
        self.assertTrue(Path(str(self.path)+'.pre-v02.sqlite3').exists())
        self.assertEqual(self.row(2)['state'],'archived');self.assertEqual(self.row(3)['state'],'forgotten')
        self.assertEqual(self.row()['expires'],'2027-01-01T00:00:00+00:00')

    def test_stable_subject_migration_preserves_vectors_and_forget_tombstone(self):
        sid=self.s.capture('alias','user','aiocqhttp:user:123','A','napcat:FriendMessage:123','测试属性',NOW)
        mid=self.s.manual('aiocqhttp:user:123','测试属性',sid,now=NOW)
        row=dict(self.s.db.execute('SELECT * FROM memories WHERE id=?',(mid,)).fetchone())
        self.s.save_vector(row,'test-space',[1.,0.])
        with self.s.tx() as db:db.execute("DELETE FROM meta WHERE key='stable_subjects_v1'")
        self.s.close();self.s=Store(self.path)
        self.assertEqual(self.row(mid)['subject'],'napcat:user:123')
        self.assertEqual(self.s.db.execute('SELECT subject FROM messages WHERE id=?',(sid,)).fetchone()[0],'napcat:user:123')
        self.assertTrue(self.s.vector_search('test-space',[1.,0.],now=NOW,subject='napcat:user:123'))
        self.assertTrue(Path(str(self.path)+'.pre-v021.sqlite3').exists())
        self.s.forget(mid)
        with self.s.tx() as db:db.execute("DELETE FROM meta WHERE key='stable_subjects_v1'")
        self.s.close();self.s=Store(self.path)
        self.assertEqual(self.row(mid)['state'],'forgotten')
        self.assertFalse(self.s.vector_search('test-space',[1.,0.],now=NOW,historical=True))

    def test_invalid_policy_rejected(self):
        for config in ({'long_initial':101},{'mid_decay_per_day':-1},{'promotion_min_days':1},{'mid_initial':float('nan')}):
            with self.assertRaises(ValueError):policy(config)

class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.s=Store(Path(self.tmp.name)/'memory.sqlite3')
    async def asyncTearDown(self):self.s.close();self.tmp.cleanup()

    async def test_engine_manual_queue_and_usage_no_weekly_llm(self):
        sid=self.s.capture('a','user','user:1','A','chat','我不吃香菜',NOW);calls=[]
        async def model(*args):
            calls.append(1)
            return SimpleNamespace(completion_text=json.dumps({'memories':[{'content':'不吃香菜','subject':'user:1','kind':'preference','evidence':[{'id':sid,'quote':'我不吃香菜'}]}]}),usage=SimpleNamespace(input=100,input_cached=30,output=50))
        engine=Engine(self.s,model,{})
        self.assertEqual((await engine.run(now=NOW))['batches'],0)
        self.assertEqual((await engine.run(manual=True,now=NOW))['memories'],1)
        await engine.run('weekly',now=NOW)
        self.assertEqual(len(calls),1);self.assertEqual(self.s.status()['usage']['input_tokens'],100)

    async def test_failure_retains_queue(self):
        self.s.capture('a','user','user:1','A','chat','我不吃香菜',NOW)
        async def fail(*args):raise RuntimeError('simulated')
        with self.assertRaises(RuntimeError):await Engine(self.s,fail,{}).run(manual=True,now=NOW)
        self.assertEqual(self.s.status()['queued'],1);self.assertEqual(self.s.status()['usage']['calls'],2)

    async def test_semantic_timeout_and_no_chat_dependency(self):
        class Slow:
            provider_config={'id':'test','embedding_model':'slow'}
            async def get_embedding(self,text):await asyncio.sleep(.2);return [1.,0.]
        sid=self.s.capture('a','user','user:1','A','chat','测试记忆')
        mid=self.s.manual('user:1','测试记忆',sid)
        row=dict(self.s.db.execute('SELECT * FROM memories WHERE id=?',(mid,)).fetchone())
        self.s.save_vector(row,namespace(Slow()),[1.,0.])
        semantic=Semantic(self.s,lambda:Slow(),{'retrieval_timeout':.01})
        with self.assertRaises(asyncio.TimeoutError):await semantic.search('晚饭吃什么')
        self.assertEqual(self.s.status()['messages'],1)

    async def test_semantic_index_and_cross_word_recall(self):
        sid=self.s.capture('a','user','user:1','A','chat','我不吃香菜')
        self.s.manual('user:1','不吃香菜',sid)
        class Embed:
            provider_config={'id':'test','embedding_model':'v1'}
            async def get_embedding(self,text):return [1.,.1]
        semantic=Semantic(self.s,lambda:Embed(),{})
        self.assertEqual(await semantic.index(),1);self.assertEqual(await semantic.index(),0)
        rows=await semantic.search('晚饭吃什么')
        self.assertEqual(rows[0]['content'],'不吃香菜')
        # Provider model changes invalidate the index without exposing old vectors.
        Embed.provider_config={'id':'test','embedding_model':'v2'}
        with self.assertRaises(IndexNotReady):await semantic.search('晚饭吃什么')
        self.assertEqual(await semantic.index(),1)

    async def test_bad_vectors_rejected(self):
        for v in ([],[0.,0.],[float('nan')],[True]):
            with self.assertRaises(ValueError):unit(v)

if __name__=='__main__':unittest.main()
