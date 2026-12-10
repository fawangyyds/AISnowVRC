"""Admin panel: one page served from the main process on 127.0.0.1.

Only what is needed to run: API key, model / relay address, persona, and
memory management (clear everything, fold into one summary, auto-summarize
threshold). The API key is write-only: it is stored in ``config.yml`` on disk
but never sent back to the browser.
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

logger = logging.getLogger(__name__)

PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>AISnowVRC 管理面板</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;padding:24px 24px 40px;background:#0f1218;color:#e6e9ef;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
.page{max-width:1100px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:0 0 12px}
.sub{color:#8b94a7;margin-bottom:18px}
.tabs{position:sticky;top:0;z-index:5;display:flex;gap:4px;padding:8px 0;margin:0 -8px 16px;
background:rgba(15,18,24,.94);backdrop-filter:blur(6px);border-bottom:1px solid #252b38}
.tab{flex:1;background:transparent;color:#aab3c5;margin:0;padding:10px 4px;border-radius:8px 8px 0 0;font-weight:600}
.tab.active{color:#fff}
#ink{position:absolute;bottom:-1px;height:2px;background:#3b82f6;border-radius:2px;transition:left .3s ease,width .3s ease}
.viewport{overflow:hidden}
.track{display:flex;transition:transform .35s ease}
.card{flex:0 0 100%;background:#171b24;border:1px solid #252b38;border-radius:12px;padding:18px}
.card.wide{margin-top:16px}
label{display:block;margin:10px 0 4px;color:#aab3c5;font-size:13px}
input,textarea,select{width:100%;background:#0f1218;border:1px solid #2c3444;color:#e6e9ef;
border-radius:8px;padding:8px 10px;font:inherit}textarea{min-height:110px;resize:vertical}
button{background:#3b82f6;border:0;color:#fff;border-radius:8px;padding:9px 16px;font:inherit;cursor:pointer;
margin:12px 8px 0 0}
button.warn{background:#b91c1c}button.ghost{background:#273044}
.row{display:flex;gap:12px}.row>*{flex:1}
#status{white-space:pre-wrap;font-size:13px;color:#aab3c5;max-height:300px;overflow:auto;background:#0f1218;
border-radius:8px;padding:10px 12px}
.muted{color:#8b94a7;font-size:13px}
#vision_img{display:block;width:100%;aspect-ratio:16/9;object-fit:contain;background:#000;border-radius:8px}
#vision_bar{display:flex;justify-content:space-between;color:#8b94a7;font-size:13px;margin:10px 0 8px}
#msg{position:fixed;right:20px;bottom:20px;background:#1f2937;padding:10px 16px;border-radius:8px;display:none}
@media(max-width:640px){body{padding:14px 12px 30px}.tab{font-size:13px}}
</style></head><body><div class="page">
<h1>AISnowVRC 管理面板</h1>
<div class="sub">只在运行期间可访问（127.0.0.1）。保存后立即生效。</div>
<nav class="tabs" id="tabs">
<button class="tab active" onclick="show(0,this)">大模型</button>
<button class="tab" onclick="show(1,this)">人设</button>
<button class="tab" onclick="show(2,this)">记忆</button>
<button class="tab" onclick="show(3,this)">语音与运行</button>
<div id="ink"></div></nav>
<div class="viewport"><div class="track" id="track">
<section class="card"><h2>大模型</h2>
<label>API Key（留空表示不修改）</label><input id="api_key" type="password" placeholder="sk-...">
<label>模型</label><input id="model">
<label>中转站 / 官方地址（OpenAI 兼容，到 /v1 为止）</label><input id="base_url">
<button onclick="save(['llm'])">保存大模型设置</button>
<button class="ghost" onclick="testLlm()">测试连接</button>
<div id="llm_result" class="muted"></div></section>

<section class="card"><h2>人设</h2>
<label>名字</label><input id="name">
<label>主人（游戏内名字）</label><input id="owner">
<label>人设描述（会作为系统提示词）</label><textarea id="persona_text"></textarea>
<label>搭讪时的自我介绍</label><textarea id="intro"></textarea>
<label>唤醒词（用逗号分隔，已包含同音字）</label><input id="wake_words">
<button onclick="save(['persona','wake'])">保存人设</button></section>

<section class="card"><h2>记忆</h2>
<div id="mem_stats" class="muted"></div>
<label>对话记录超过多少字时自动总结一次</label><input id="auto_chars" type="number" min="0">
<div class="muted">0 表示关闭自动总结。总结会把记录压缩成一条简短记忆。</div>
<label>当前记忆</label><textarea id="summary" readonly></textarea>
<button onclick="mem('summarize')">总结记忆</button>
<button class="warn" onclick="if(confirm('确定删除全部记忆和总结吗？'))mem('clear')">清理全部记忆</button>
<button class="ghost" onclick="save(['memory'])">保存自动总结阈值</button>
<div id="mem_msg" class="muted"></div></section>

<section class="card"><h2>语音与运行</h2>
<label>GPT-SoVITS 地址</label><input id="tts_url">
<label>音色 ID（v3 接口）</label><input id="voice_id">
<label>播放设备（名称包含即可，留空=系统默认）</label><input id="output_device">
<button onclick="save(['tts'])">保存语音设置</button>
<div class="row" style="margin-top:12px">
<button class="ghost" onclick="setMode('follow')">跟随模式</button>
<button class="ghost" onclick="setMode('socialize')">搭讪模式</button>
<button class="ghost" onclick="setMode('idle')">待机</button></div></section>
</div></div>

<section class="card wide"><h2>运行状态</h2><div id="status">加载中…</div>
<h2 style="margin-top:18px">雪儿看到的画面（本地检测，不经过大模型）</h2>
<div id="vision_bar"><span id="vision_text">加载中…</span><span>每秒刷新</span></div>
<img id="vision_img" alt="还没有画面"></section>
</div>
<div id="msg"></div>
<script>
const TABS=['大模型','人设','记忆','语音与运行'];
// Slide the cards so the chosen one fills the viewport; the blue marker follows its tab.
function show(index,button){
 document.getElementById('track').style.transform='translateX(-'+index*100+'%)';
 document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('active',b===button));
 const ink=document.getElementById('ink'),r=button.getBoundingClientRect(),p=button.parentElement;
 ink.style.left=(r.left-p.getBoundingClientRect().left)+'px';ink.style.width=r.width+'px';
 document.title=TABS[index]+' - AISnowVRC 管理面板'}
async function api(path,body){const r=await fetch('/api/'+path,body?{method:'POST',
headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:undefined);return r.json()}
function toast(t){const m=document.getElementById('msg');m.textContent=t;m.style.display='block';
setTimeout(()=>m.style.display='none',2500)}
function val(id){return document.getElementById(id).value}
function fill(c){
 val('model').value=c.llm.model||'';val('base_url').value=c.llm.base_url||'';
 document.getElementById('api_key').placeholder=c.llm.api_key_set?'已保存（不显示）':'sk-...';
 val('name').value=c.persona.name||'';val('owner').value=c.persona.owner||'';
 val('persona_text').value=c.persona.text||'';val('intro').value=c.persona.intro||'';
 val('wake_words').value=(c.wake.words||[]).join('，');
 val('auto_chars').value=c.memory.auto_summarize_chars;
 val('tts_url').value=c.tts.base_url||'';val('voice_id').value=c.tts.voice_id||'';
 val('output_device').value=c.tts.output_device||''}
async function load(){fill(await api('config'));await status()}
async function status(){const s=await api('status');
 document.getElementById('status').textContent=[
  '模式：'+({follow:'跟随',socialize:'搭讪',idle:'待机'}[s.mode]||s.mode)+(s.mode==='socialize'?'（'+s.social_state+'）':''),
  '正在说话/思考：'+(s.busy?'是':'否'),
  '识别：'+(s.asr||'未启动')+'　说话人：'+s.speakers,
  '采集：'+s.capture,'视觉：'+(s.vision||'不可用'),'模型动作：'+s.emotes,
  '',(s.log||[]).join('\\n')].join('\\n');
 document.getElementById('summary').value=s.memory.summary||'';
 document.getElementById('vision_text').textContent=s.vision||'不可用';
 document.getElementById('mem_stats').textContent='对话记录 '+s.memory.entries+' 条 / '+s.memory.chars+' 字'
  +(s.memory.auto_summarize_chars?'（超过 '+s.memory.auto_summarize_chars+' 字自动总结）':'（自动总结已关闭）')}
async function save(sections){
 const body={};
 if(sections.includes('llm')){body.llm={model:val('model'),base_url:val('base_url')};
  if(val('api_key'))body.llm.api_key=val('api_key')}
 if(sections.includes('persona'))
  body.persona={name:val('name'),owner:val('owner'),text:val('persona_text'),intro:val('intro')};
 if(sections.includes('wake'))body.wake={words:val('wake_words').split(/[,，\\n]+/).map(s=>s.trim()).filter(Boolean)};
 if(sections.includes('memory'))body.memory={auto_summarize_chars:Number(val('auto_chars'))||0};
 if(sections.includes('tts'))
  body.tts={base_url:val('tts_url'),voice_id:val('voice_id'),output_device:val('output_device')};
 const r=await api('config',body);toast(r.ok?'已保存':'保存失败：'+r.error);if(r.ok){val('api_key').value='';load()}}
async function mem(action){const r=await api('memory/'+action,{});
 toast(r.ok?(action==='clear'?'已清理全部记忆':'已总结为一条记忆'):'失败：'+r.error);status()}
async function setMode(mode){const r=await api('mode',{mode});toast(r.ok?'已切换':'失败：'+r.error);status()}
async function testLlm(){const e=document.getElementById('llm_result');e.textContent='测试中…';
 const r=await api('test/llm',{});e.textContent=r.ok?('正常，回复：'+r.reply+'（'+r.seconds+' 秒）'):('失败：'+r.error)}
setInterval(status,3000);load();
// The picture endpoint answers with JSON until the first frame exists: show the reason instead of a broken image.
setInterval(()=>{const i=document.getElementById('vision_img');i.src='/api/vision/frame?t='+Date.now()},1000);
document.getElementById('vision_img').addEventListener('error',()=>{const i=document.getElementById('vision_img');
 if(i.src){i.style.opacity=0}});
document.getElementById('vision_img').addEventListener('load',()=>{document.getElementById('vision_img').style.opacity=1});
window.addEventListener('resize',()=>{const b=document.querySelector('.tab.active');if(b)show([...b.parentElement
 .querySelectorAll('.tab')].indexOf(b),b)});
show(0,document.querySelector('.tab.active'));
</script></body></html>
"""


class Panel:
    """HTTP server on a daemon thread; ``handler`` supplies the callbacks."""

    def __init__(self, host: str, port: int, handler, frame=None):
        self.handler = handler
        #: Returns the latest annotated JPEG (or None) for ``GET /api/vision/frame``.
        self.frame = frame
        self._server: ThreadingHTTPServer | None = None
        self._host, self._port = host, int(port)
        panel = self

        class Request(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # keep the console readable
                logger.debug("panel: " + fmt, *args)

            def _reply(self, payload: Any, status: int = 200) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self._write(body)

            def _write(self, body: bytes) -> None:
                # The browser drops a connection now and then (picture requested before the first
                # frame exists); that is not an error worth a traceback.
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

            def do_GET(self) -> None:
                if self.path in ("/", "/index.html"):
                    body = PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self._write(body)
                elif self.path.startswith("/api/vision/frame"):
                    jpeg = panel.frame() if panel.frame else None
                    if not jpeg:
                        self._reply({"ok": False, "error": "no picture yet"})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self._write(jpeg)
                elif self.path.startswith("/api/"):
                    self._reply(panel.handler("GET", self.path[len("/api/"):], None))
                else:
                    self._reply({"ok": False, "error": "not found"}, 404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    payload = json.loads(self.rfile.read(length) or b"{}") if length else {}
                except ValueError:
                    payload = {}
                if self.path.startswith("/api/"):
                    self._reply(panel.handler("POST", self.path[len("/api/"):], payload))
                else:
                    self._reply({"ok": False, "error": "not found"}, 404)

        self._Request = Request

    def start(self) -> bool:
        try:
            self._server = ThreadingHTTPServer((self._host, self._port), self._Request)
        except OSError as exc:
            logger.error("panel: cannot listen on %s:%d (%s)", self._host, self._port, exc)
            return False
        ThreadingHTTPServer.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, name="panel", daemon=True).start()
        logger.info("panel: http://%s:%d", self._host, self._port)
        return True

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
