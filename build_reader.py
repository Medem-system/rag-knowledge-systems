"""Build a self-contained, read-only browser for the measured run."""

from pathlib import Path
import json
from base64 import b64encode

base = Path(__file__).parent
lockup = b64encode((base / "docs/em-lockup.png").read_bytes()).decode("ascii")
records = json.loads((base / "evaluation/run/traces.json").read_text())
summary = json.loads((base / "evaluation/run/summary.json").read_text())
data = json.dumps(records).replace("<", "\\u003c")
page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Intelligent Knowledge Systems · Evidence desk</title>
<style>*{box-sizing:border-box}body{margin:0;color:#142d2b;background:#f4f3ec;font:17px/1.5 system-ui,sans-serif}
header{background:#0D1915;color:#fff;padding:19px max(5vw,20px);display:flex;align-items:center;justify-content:space-between}
.brand{display:block;width:clamp(150px,33vw,280px);height:auto}header{gap:18px}header span{font-size:14px}main{max-width:1070px;margin:42px auto;padding:0 25px}
h1{font:clamp(35px,5vw,61px)/1.07 Georgia,serif;margin:0 0 14px}p{margin:8px 0 18px}.intro{max-width:720px;color:#425650}
.grid{display:grid;grid-template-columns: minmax(0,1.3fr) minmax(0,1fr);gap:30px}
label,h2,summary{font-size:15px;font-weight:650}select{font:inherit;width:100%;margin:7px 0 25px;padding:12px;border:1px solid #87978b;border-radius:4px;background:white}
article,aside{background:white;border-top:4px solid #376456;padding:22px;border-radius:4px}h2{margin:0 0 10px}.answer{font:26px/1.35 Georgia,serif}
blockquote{margin:14px 0;padding-left:13px;border-left:3px solid #ba9855}code{font:13px/1.4 ui-monospace,monospace;overflow-wrap:anywhere}
small{color:#4b6159}.status{color:#26644e;font-weight:750}.detail{margin-top:24px}details{margin-top:14px}ol{padding-left:22px}
@media(max-width:700px){main{margin:24px auto}.grid{grid-template-columns:1fr;gap:12px}header span{max-width:45%;text-align:right}header span{font-size:12px}}</style>
<header><img class="brand" alt="Elen Medem" src="data:image/png;base64,LOGO"><span>RAG architecture &amp; AI evaluation</span></header>
<main><h1>Handbook evidence desk</h1><p class="intro">Explore a recorded query from the local model run. Compare its answer with the cited handbook section and the expected outcome.</p>
<label for="question">Evaluation question</label><select id="question"></select>
<div class="grid"><article><h2>System response</h2><span class="status" id="status"></span><p class="answer" id="answer"></p><div id="citations"></div></article>
<aside><h2>Evaluation trace</h2><p id="verdict"></p><small>Graph path</small><p id="path"></p><small>Model usage and elapsed time</small><p id="usage"></p><details open><summary>Retrieval benchmark · top three</summary><ol id="rank"></ol></details></aside></div>
<p class="detail"><small>Recorded synthetic acceptance set. The retrieval benchmark runs for every question, including early exits. Use the local CLI for a new question.</small></p></main>
<script type="application/json" id="records">DATA</script><script>
const rows=JSON.parse(document.querySelector('#records').textContent); const el=id=>document.getElementById(id);
function node(tag,text){let n=document.createElement(tag);n.textContent=text;return n}
rows.forEach((r,i)=>el('question').add(new Option(r.id+' · '+r.scope+' · '+r.question,i)));
function show(){const r=rows[Number(el('question').value)];el('status').textContent=r.result.status.toUpperCase();el('answer').textContent=r.result.answer;
el('citations').replaceChildren();r.result.citations.forEach(c=>{const b=node('blockquote',c.quote);b.append(document.createElement('br'),node('code',c.file+' / '+c.heading));el('citations').append(b)});
el('verdict').textContent=(r.exact_outcome?'Matched':'Disagreed with')+' the expected outcome ('+r.status+').';el('path').textContent=r.trace.join(' → ');
el('usage').textContent=r.tokens.input+' input tokens · '+r.tokens.output+' output tokens · '+r.latency_ms+' ms';
el('rank').replaceChildren(...r.retrieval.hybrid.top3.map(k=>{const li=document.createElement('li');li.append(node('code',k));return li}));}
const index=rows.findIndex(r=>r.id===location.hash.slice(1));el('question').selectedIndex=index<0?0:index;el('question').onchange=show;show();</script></html>"""
(base / "docs/evidence-desk.html").write_text(page.replace("LOGO", lockup).replace(">DATA<", ">" + data + "<"))
