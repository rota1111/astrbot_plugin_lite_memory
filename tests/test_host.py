"""Host contract tests. Run inside AstrBot; no real API, QQ or production DB."""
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
    def __init__(self,text='我喜欢蓝色鲸鱼',session='qq:FriendMessage:1',mid='1',admin=True):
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


@unittest.skipUnless(AVAILABLE,'requires AstrBot runtime')
class HostTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
        from astrbot_plugin_lite_memory.main import ThreeMemory,StarTools
        self.tmp=tempfile.TemporaryDirectory()
        with patch.object(StarTools,'get_data_dir',return_value=Path(self.tmp.name)):
            self.plugin=ThreeMemory(SimpleNamespace(),{'automatic_jobs':False})

    async def asyncTearDown(self):
        await self.plugin.terminate();self.tmp.cleanup()

    async def test_admin_command_and_cross_session_injection(self):
        e=Event('/记忆 记住 我喜欢蓝色鲸鱼')
        output=[x async for x in self.plugin._command(e)]
        self.assertIn('已保存长期记忆',output[0])
        req=SimpleNamespace(system_prompt='原人格',contexts=[])
        other=Event('蓝色鲸鱼怎么样',session='qq:FriendMessage:new',mid='2')
        await self.plugin.inject(other,req)
        self.assertIn('我喜欢蓝色鲸鱼',req.system_prompt)
        self.assertEqual(req.contexts,[])
        rows=self.plugin.store.search('蓝色鲸鱼')
        self.assertEqual(rows[0]['subject'],'qq:user:1')

    async def test_non_admin_cannot_modify_memory(self):
        output=[x async for x in self.plugin._command(Event('/记忆 记住 不能保存',admin=False))]
        self.assertIn('仅限管理员',output[0])
        self.assertFalse(self.plugin.store.search('不能保存'))

    async def test_request_dedup_and_bot_attribution(self):
        e=Event();await self.plugin.observe(e)
        await self.plugin.inject(e,SimpleNamespace(system_prompt=''))
        self.assertEqual(self.plugin.store.status()['messages'],1)
        await self.plugin.response(e,SimpleNamespace(completion_text='我会记得蓝色鲸鱼',tools_call_name=[]))
        rows=self.plugin.store.search('蓝色鲸鱼',raw=True)
        self.assertEqual({r['role'] for r in rows},{'user','bot'})

    async def test_forget_command_blocks_tool_recall(self):
        e=Event('/记忆 记住 喜欢蓝色鲸鱼')
        _=[x async for x in self.plugin._command(e)]
        mid=self.plugin.store.search('蓝色鲸鱼')[0]['id']
        _=[x async for x in self.plugin._command(Event(f'/记忆 忘记 {mid}',mid='2'))]
        self.assertIn('未找到',await self.plugin.recall(e,'蓝色鲸鱼',True))
        self.assertEqual(await self.plugin.sources(e,'蓝色鲸鱼'),'[]')

    async def test_model_budget_does_not_mutate_chat_provider(self):
        seen=[]
        class FakeProvider:
            provider_config={'model':'gemini-test','custom_extra_body':{'temperature':.8}}
            async def text_chat(self,**kwargs):
                seen.append(self.provider_config)
                return SimpleNamespace(completion_text='{"memories":[]}',usage=None)
        provider=FakeProvider()
        self.plugin.context=SimpleNamespace(get_provider_by_id=lambda _:provider)
        await self.plugin._model('test','system')
        self.assertEqual(seen[0]['custom_extra_body']['max_output_tokens'],4096)
        self.assertEqual(provider.provider_config['custom_extra_body'],{'temperature':.8})


if __name__=='__main__':unittest.main()
