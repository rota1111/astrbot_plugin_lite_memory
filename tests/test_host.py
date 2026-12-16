"""Contracts against AstrBot; synthetic input, no real API, QQ, or production DB."""
import asyncio
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import astrbot
    AVAILABLE=True
except ImportError:
    AVAILABLE=False

class Event:
    def __init__(self,text='我不吃香菜',session='qq:FriendMessage:1',mid='1',admin=True):
        self.text=text;self.unified_msg_origin=session;self.message_obj=SimpleNamespace(message_id=mid)
        self.extra={};self.admin=admin
    def get_platform_name(self):return 'qq'
    def get_sender_id(self):return '1'
    def get_sender_name(self):return '测试用户'
    def get_extra(self,k):return self.extra.get(k)
    def set_extra(self,k,v):self.extra[k]=v
    def get_message_str(self):return self.text
    def is_admin(self):return self.admin
    def plain_result(self,text):return text

class Embed:
    provider_config={'id':'fake','embedding_model':'test-v1'}
    async def get_embedding(self,text):return [1.,.1]

@unittest.skipUnless(AVAILABLE,'requires AstrBot runtime')
class HostTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
        from astrbot_plugin_lite_memory.main import LiteMemory,StarTools
        self.tmp=tempfile.TemporaryDirectory()
        context=SimpleNamespace(get_provider_by_id=lambda _:Embed())
        with patch.object(StarTools,'get_data_dir',return_value=Path(self.tmp.name)):
            self.plugin=LiteMemory(context,{'automatic_jobs':False,'embedding_provider_id':'fake'})
    async def asyncTearDown(self):
        await self.plugin.terminate();self.tmp.cleanup()

    async def remember(self):
        return [x async for x in self.plugin._command(Event('/memory remember 不吃香菜'))]

    async def test_admin_command_and_cross_session_semantic_injection(self):
        self.assertIn('初始强度80',(await self.remember())[0])
        await self.plugin.semantic.index()
        req=SimpleNamespace(system_prompt='原人格',contexts=[])
        await self.plugin.inject(Event('晚饭吃什么',session='qq:FriendMessage:new',mid='2'),req)
        self.assertIn('不吃香菜',req.system_prompt);self.assertEqual(req.contexts,[])

    async def test_other_user_cannot_recall_or_change_memory(self):
        await self.remember()
        await self.plugin.semantic.index()
        event = Event("晚饭吃什么", mid="other")
        event.get_sender_id = lambda: "2"
        req = SimpleNamespace(system_prompt="")
        await self.plugin.inject(event, req)
        self.assertNotIn("香菜", req.system_prompt)
        self.assertNotIn("香菜", await self.plugin.recall(event, "饮食", True))
        self.assertEqual(await self.plugin.sources(event, "香菜"), "[]")
        for cmd in ("forget 1", "edit 1 新内容"):
            event.text = "/memory " + cmd
            _ = [x async for x in self.plugin._command(event)]
        self.assertIn("不吃香菜", await self.plugin.recall(Event(), "饮食"))

    async def test_topic_switch_keeps_history_out_of_automatic_search(self):
        req = SimpleNamespace(system_prompt="", contexts=[{"role": "user", "content": "想学日语"}])
        with patch.object(self.plugin.semantic, "search", return_value=[]) as search:
            await self.plugin.inject(Event("晚饭吃什么"), req)
            search.assert_awaited_once_with("晚饭吃什么", subject="qq:user:1", limit=6)
        self.assertEqual(req.contexts, [{"role": "user", "content": "想学日语"}])

    async def test_injection_and_tool_persist_candidates_without_credit(self):
        await self.remember()
        await self.plugin.semantic.index()
        before=dict(self.plugin.store.db.execute('SELECT * FROM memories').fetchone())
        event=Event('晚饭吃什么',mid='recall-new')
        await self.plugin.inject(event,SimpleNamespace(system_prompt='',contexts=[]))
        self.assertIn('不吃香菜',await self.plugin.recall(event,'饮食'))
        hits=self.plugin.store.db.execute('SELECT * FROM recall_hits').fetchall()
        self.assertEqual(len(hits),1)
        self.assertEqual(dict(self.plugin.store.db.execute('SELECT * FROM memories').fetchone()),before)

    async def test_non_admin_cannot_modify(self):
        output=[x async for x in self.plugin._command(Event('/memory remember 不吃香菜',admin=False))]
        self.assertIn('仅限管理员',output[0]);self.assertEqual(self.plugin.store.status()['memories'],[])

    async def test_capture_dedup_no_automatic_extraction_until_compression(self):
        event=Event();await self.plugin.observe(event)
        await self.plugin.inject(event,SimpleNamespace(system_prompt=''))
        self.assertEqual(self.plugin.store.status()['messages'],1)
        self.assertEqual(self.plugin.store.status()['queued'],0)
        await self.plugin.response(event,SimpleNamespace(completion_text='知道啦',tools_call_name=[]))
        roles={r[0] for r in self.plugin.store.db.execute('SELECT role FROM messages')}
        self.assertEqual(roles,{'user','bot'})

    async def test_forget_removes_tool_and_raw_visibility(self):
        await self.remember();await self.plugin.semantic.index()
        _=[x async for x in self.plugin._command(Event('/memory forget 1',mid='2'))]
        self.assertIn('no_match',await self.plugin.recall(Event(),'晚饭吃什么',True))
        self.assertEqual(await self.plugin.sources(Event(),'香菜'),'[]')

    async def test_tool_reports_no_match_timeout_unavailable_and_index_not_ready(self):
        import json
        from astrbot_plugin_lite_memory.semantic import IndexNotReady
        async def empty(*args,**kwargs):return []
        self.plugin.semantic.search=empty
        self.assertEqual(json.loads(await self.plugin.recall(Event(),'食物'))['status'],'no_match')
        for error,status in [(asyncio.TimeoutError(),'timeout'),(IndexNotReady(),'index_not_ready'),(RuntimeError(),'unavailable')]:
            async def fail(*args,**kwargs):raise error
            self.plugin.semantic.search=fail
            self.assertEqual(json.loads(await self.plugin.recall(Event(),'食物'))['status'],status)

    async def test_identity_uses_stable_instance_not_adapter_type(self):
        event=Event(session='napcat:FriendMessage:1')
        event.get_platform_name=lambda:'aiocqhttp'
        self.assertEqual(self.plugin.identity(event)[0],'napcat:user:1')

    async def test_embedding_failure_preserves_core_and_chat(self):
        await self.remember()
        self.plugin.context=SimpleNamespace(get_provider_by_id=lambda _:None)
        req=SimpleNamespace(system_prompt='人格',contexts=[])
        await self.plugin.inject(Event(),req)
        self.assertTrue(req.system_prompt.startswith('人格'));self.assertEqual(req.contexts,[])

    async def test_model_budget_is_request_local(self):
        seen=[]
        class Fake:
            provider_config={'model':'gemini-test','custom_extra_body':{'temperature':.8}}
            async def text_chat(self,**kwargs):
                seen.append(self.provider_config)
                return SimpleNamespace(completion_text='{"memories":[]}',usage=None)
        provider=Fake();self.plugin.context=SimpleNamespace(get_provider_by_id=lambda _:provider)
        await self.plugin._model('test','system')
        self.assertEqual(seen[0]['custom_extra_body']['max_output_tokens'],4096)
        self.assertEqual(provider.provider_config['custom_extra_body'],{'temperature':.8})

    async def test_internal_requests_never_become_chat(self):
        for text in ("<system_reminder>\n# CRON JOB CONTEXT\njob", "Generate a summary of our previous conversation history.\n<extra_instruction>test", "Our previous history conversation summary: abc"):
            event=Event(text)
            await self.plugin.observe(event)
            await self.plugin.inject(event,SimpleNamespace(system_prompt=""))
            await self.plugin.response(event,SimpleNamespace(completion_text="internal result"))
        self.assertEqual(self.plugin.store.status()["messages"],0)

    async def test_async_summary_preserves_new_turns_and_checks_prefix(self):
        from astrbot_plugin_lite_memory import compression,deferred
        from astrbot.core.agent.context.manager import ContextManager
        from astrbot.core.agent.context.config import ContextConfig
        from astrbot.core.agent.message import Message
        gate=asyncio.Event()
        class Provider:
            provider_config={}
            async def text_chat(self,**kwargs):
                await gate.wait()
                return SimpleNamespace(role="assistant",completion_text="condensed")
        self.plugin.config["automatic_jobs"]=True
        compression.install(self.plugin,self.plugin._compressed,self.plugin._compression_boundary)
        self.plugin.bridge_installed=True
        event=Event()
        await self.plugin.observe(event)
        await self.plugin.agent_begin(event,None)
        manager=ContextManager(ContextConfig(max_context_tokens=1000,llm_compress_provider=Provider()))
        messages=[Message(role="system",content="persona"),Message(role="user",content="old"),Message(role="assistant",content="answer"),Message(role="user",content="current")]
        with patch.object(manager.token_counter,"count_tokens",side_effect=lambda msgs,usage=0:usage or len(msgs)*20):
            self.assertIs(await manager.process(messages,499),messages)
            self.assertFalse(deferred.jobs)
            for mismatch in (True,False):
                result=await asyncio.wait_for(manager.process(messages,500),1)
                self.assertIs(result,messages)
                self.assertEqual(self.plugin.store.status()["queued"],0)
                job=next(iter(deferred.jobs.values()))
                gate.set()
                self.assertIsNotNone(await job.task)
                current=list(messages)+[Message(role="assistant",content="new reply"),Message(role="user",content="follow up")]
                if mismatch: current[1]=Message(role="user",content="different")
                result=await manager.process(current,100)
                if mismatch:
                    self.assertIs(result,current)
                    gate.clear()
                else:
                    self.assertIn("condensed",result[1].content)
                    self.assertEqual(result[-3:],current[-3:])
                    self.assertEqual(self.plugin.store.status()["queued"],1)
            result=await asyncio.wait_for(manager.process(messages,960),1)
            self.assertEqual(result[-1].content,"current")
            self.assertNotIn(messages[1],result)
        await self.plugin.agent_done(event,None,None)

    async def test_real_turn_truncation_scoped_bridge_and_restore(self):
        from astrbot_plugin_lite_memory import compression
        from astrbot.core.agent.context.manager import ContextManager
        from astrbot.core.agent.context.config import ContextConfig
        from astrbot.core.agent.message import Message
        base=ContextManager.process
        self.plugin.config['automatic_jobs']=True
        compression.install(self.plugin,self.plugin._compressed,self.plugin._compression_boundary)
        self.plugin.bridge_installed=True
        event=Event();await self.plugin.observe(event)
        manager=ContextManager(ContextConfig(enforce_max_turns=1))
        messages=[Message(role='user',content='old'),Message(role='assistant',content='old answer'),Message(role='user',content='new'),Message(role='assistant',content='new answer')]
        # A compression without a bound event must never enqueue another chat.
        await manager.process(messages)
        self.assertEqual(self.plugin.store.status()['queued'],0)
        await self.plugin.agent_begin(event,None)
        result=await manager.process(messages)
        self.assertLess(len(result),len(messages));self.assertEqual(self.plugin.store.status()['queued'],1)
        await self.plugin.agent_done(event,None,None)
        await self.plugin.terminate()
        self.assertIs(ContextManager.process,base)
        self.plugin.bridge_installed=False

    async def test_stale_binding_cannot_claim_another_runner(self):
        from astrbot_plugin_lite_memory import compression
        from astrbot.core.agent.context.manager import ContextManager
        from astrbot.core.agent.context.config import ContextConfig
        from astrbot.core.agent.message import Message
        self.plugin.config['automatic_jobs']=True
        compression.install(self.plugin,self.plugin._compressed,self.plugin._compression_boundary)
        self.plugin.bridge_installed=True
        event=Event();await self.plugin.observe(event)
        await self.plugin.agent_begin(event,SimpleNamespace(messages=[]))
        messages=[Message(role='user',content='one'),Message(role='assistant',content='two'),Message(role='user',content='three'),Message(role='assistant',content='four')]
        await ContextManager(ContextConfig(enforce_max_turns=1)).process(messages)
        self.assertEqual(self.plugin.store.status()['queued'],0)
        await self.plugin.agent_done(event,None,None)

    async def test_unchanged_context_does_not_enqueue(self):
        from astrbot_plugin_lite_memory import compression
        from astrbot.core.agent.context.manager import ContextManager
        from astrbot.core.agent.context.config import ContextConfig
        from astrbot.core.agent.message import Message
        self.plugin.config['automatic_jobs']=True
        compression.install(self.plugin,self.plugin._compressed,self.plugin._compression_boundary)
        self.plugin.bridge_installed=True
        event=Event();await self.plugin.observe(event);await self.plugin.agent_begin(event,None)
        await ContextManager(ContextConfig()).process([Message(role='user',content='hello')])
        self.assertEqual(self.plugin.store.status()['queued'],0)
        await self.plugin.agent_done(event,None,None)

    async def test_token_compression_queues_even_with_same_message_count(self):
        from astrbot_plugin_lite_memory import compression
        from astrbot.core.agent.context.manager import ContextManager
        from astrbot.core.agent.context.config import ContextConfig
        from astrbot.core.agent.message import Message
        class Compressor:
            def should_compress(self,messages,tokens,maximum):return any(m.content=='old' for m in messages)
            async def __call__(self,messages):return [Message(role='user',content='summary')]
        self.plugin.config['automatic_jobs']=True
        compression.install(self.plugin,self.plugin._compressed,self.plugin._compression_boundary)
        self.plugin.bridge_installed=True
        event=Event();await self.plugin.observe(event);await self.plugin.agent_begin(event,None)
        manager=ContextManager(ContextConfig(max_context_tokens=100,custom_compressor=Compressor()))
        result=await manager.process([Message(role='user',content='old')])
        self.assertEqual(result[0].content,'summary');self.assertEqual(self.plugin.store.status()['queued'],1)
        await self.plugin.agent_done(event,None,None)

if __name__=='__main__':unittest.main()
