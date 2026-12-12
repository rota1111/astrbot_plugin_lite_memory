"""Dashboard contracts: auth, pagination, provenance and no forgotten-content leaks."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

try:
    import astrbot
    AVAILABLE=True
except ImportError:
    AVAILABLE=False

@unittest.skipUnless(AVAILABLE,'requires AstrBot runtime')
class PageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        from astrbot_plugin_lite_memory.page_api import PageAPI
        from astrbot_plugin_lite_memory.store import Store
        self.tmp=tempfile.TemporaryDirectory();self.store=Store(Path(self.tmp.name)/'test.sqlite3')
        self.plugin=SimpleNamespace(store=self.store,stopped=False,config={},bridge_installed=True,last_background_error=None,_embedding_provider=lambda:None)
        self.api=PageAPI(self.plugin)
        self.sid=self.store.capture('a','user','test:user:1','A','test:FriendMessage:1','我喜欢香菜 <img src=x onerror=alert(1)>')
        self.mid=self.store.manual('test:user:1','喜欢香菜',self.sid)

    async def asyncTearDown(self):self.store.close();self.tmp.cleanup()

    async def call(self,name,query='',username='admin'):
        from starlette.requests import Request
        from astrbot.api.web import PluginRequest,bind_request_context
        scope={'type':'http','method':'GET','path':'/api/plug/astrbot_plugin_lite_memory/manage/'+name,'query_string':query.encode(),'headers':[],'scheme':'http','server':('test',80)}
        req=PluginRequest(Request(scope),username=username)
        with bind_request_context(req):response=await getattr(self.api,name)()
        return response.status_code,json.loads(response.body)

    async def test_requires_host_identity(self):
        for name in ('status','records','detail'):
            code,payload=await self.call(name,username=None)
            self.assertEqual(code,401);self.assertNotIn('data',payload)

    async def test_stopped_plugin_does_not_access_closed_store(self):
        self.plugin.stopped=True;self.store.close()
        self.assertEqual((await self.call('records'))[0],503)

    async def test_counts_and_paginated_short_records_no_model(self):
        self.store.capture('pending','user','test:user:1','A','chat','待整理资料')
        code,payload=await self.call('status');self.assertEqual(code,200)
        self.assertEqual(payload['data']['counts'],{'short':1,'mid':0,'long':1,'self':0,'interaction':0})
        code,payload=await self.call('records','layer=short&size=1&page=1')
        self.assertEqual(code,200);self.assertEqual(payload['data']['total'],1)
        self.assertNotIn('content',payload['data']['items'][0])
        self.assertIn('待整理',payload['data']['items'][0]['preview'])
        self.assertEqual((await self.call('records','layer=short&size=1&page=2'))[1]['data']['items'],[])

    async def test_hidden_processed_and_decayed_records(self):
        self.assertEqual(self.store.panel_records('short')['total'],0)
        self.assertEqual(self.store.panel_records('short',state='processed')['total'],0)
        with self.store.tx():
            self.store.db.execute("UPDATE memories SET strength=0 WHERE id=?",(self.mid,))
        self.assertEqual(self.store.panel_records('long')['total'],0)
        self.assertEqual(self.store.panel_status()['counts']['long'],0)
        self.assertIsNotNone(self.store.panel_detail('long',self.mid))

    async def test_memory_detail_includes_provenance_not_vectors(self):
        code,payload=await self.call('detail',f'layer=long&id={self.mid}')
        self.assertEqual(code,200);self.assertEqual(payload['data']['sources'][0]['id'],self.sid)
        self.assertEqual(payload['data']['record']['strength'],80)
        self.assertNotIn('fingerprint',payload['data']['record'])
        self.assertEqual((await self.call('detail',f'layer=mid&id={self.mid}'))[0],404)

    async def test_invalid_layers_pagination_and_ids(self):
        for query in ('layer=users','layer=short&page=-1','layer=mid&size=500','layer=short&state=active','page=abc'):
            self.assertEqual((await self.call('records',query))[0],400)
        self.assertEqual((await self.call('detail','layer=short&id=-1'))[0],400)

    async def test_forgotten_memory_masked_and_cannot_be_found_by_content(self):
        self.store.forget(self.mid)
        code,payload=await self.call('detail',f'layer=long&id={self.mid}')
        self.assertEqual(code,200);self.assertEqual(payload['data']['record']['content'],'[已主动忘记]')
        self.assertEqual(payload['data']['sources'],[])
        code,payload=await self.call('records','layer=long&q=%E9%A6%99%E8%8F%9C')
        self.assertEqual(payload['data']['total'],0)
        self.assertEqual((await self.call('records','layer=short'))[1]['data']['total'],0)

    async def test_filter_is_literal_and_sql_injection_safe(self):
        self.store.capture('b','user','test:user:1','A','chat','折扣100%_真实')
        self.assertEqual(self.store.panel_records('short',query='%_')['total'],1)
        self.assertEqual(self.store.panel_records('short',query="' OR 1=1 --")['total'],0)

if __name__=='__main__':unittest.main()
