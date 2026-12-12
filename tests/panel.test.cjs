// Exercise the real page script with the same unwrapped bridge payloads AstrBot uses.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {parseHTML} = require('linkedom');
const html = fs.readFileSync('pages/memory/index.html', 'utf8');
const script = html.split('<script>').at(-1).split('</script>')[0];
const tick = () => new Promise(resolve => setTimeout(resolve, 20));
async function run() {
  const {window, document} = parseHTML(html);
  window.parent = {};
  window.location = new URL('http://localhost:6185');
  let fail = false;
  const calls = [];
  const record = {id:1, subject:'test:user:1', name:'测试用户', role:'user', preview:'<img src=x onerror=alert(1)>', state:'active', strength:80, confirmed:'2026-11-30T08:00:00+00:00'};
  window.AstrBotPluginPage = {apiGet:async (path, params) => {
    calls.push([path, params]);
    if(fail) throw new Error('test failure');
    if(path.endsWith('/status')) return {counts:{short:21,mid:1,long:1,self:2,interaction:3},indexed:2,queued:1,compression_bridge:true};
    if(path.endsWith('/records')) return {items:[record],total:params.layer==='short'?21:1,page:params.page,size:20};
    if(path.endsWith('/detail')) return {record:{...record,content:'<script>unsafe</script>',kind:'fact'},sources:[{id:2,name:'A',subject:'test:user:1',quote:'<img src=x>',occurred:record.confirmed}],source_count:1};
  }};
  const dialog = document.getElementById('detail');
  dialog.showModal = () => {dialog.open = true;};
  dialog.close = () => {dialog.open = false;};
  vm.runInNewContext(script, {window,document,URL,AbortController,setTimeout,clearTimeout,console,fetch:async()=>({status:401,ok:false})});
  await tick();
  assert.equal(document.getElementById('count-short').textContent,'21');
  assert.match(document.getElementById('rows').textContent, /<img src=x/);
  assert.equal(document.querySelectorAll('img').length,0,'content must remain text');
  document.getElementById('next').click();await tick();
  assert.equal(document.getElementById('page-label').textContent,'2 / 2');
  document.querySelector('[data-layer="long"]').click();await tick();
  assert.equal(document.getElementById('page-label').textContent,'1 / 1');
  assert.equal(document.querySelector('[data-layer="long"]').getAttribute('aria-selected'),'true');
  document.querySelector('#rows button').click();await tick();
  assert.equal(dialog.open,true);
  assert.match(document.getElementById('detail-body').textContent,/<script>unsafe/);
  assert.equal(document.querySelectorAll('img').length,0);
  document.getElementById('close-detail').click();assert.equal(dialog.open,false);
  for(const layer of ['self','interaction']){
    document.querySelector('[data-layer="'+layer+'"]').click();await tick();
    assert.equal(calls.at(-1)[1].layer,layer);
    assert.match(document.getElementById('state').textContent,/待证实/);
  }
  fail = true;document.getElementById('refresh').click();await tick();
  assert.match(document.getElementById('notice').textContent,/登录/);
  assert.match(document.getElementById('rows').textContent,/读取失败/);
  assert.equal(document.getElementById('next').disabled,true);
  assert(calls.some(([path])=>path==='manage/records'));
  console.log('PASS: bridge payloads, layer tabs, paging, provenance dialog, XSS-safe rendering, failure states');
}
run().catch(error=>{console.error(error);process.exitCode=1;});
