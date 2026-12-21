"""Build a stand-alone local comparison from the two audited summary files."""

import argparse
import json
from pathlib import Path

PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WebShop 在线训练对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f5;color:#132d34;font:16px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:970px;margin:auto;padding:4vw 4vw 48px}h1{font-size:clamp(24px,4vw,38px);margin:8px 0}
p{color:#49606a}small{letter-spacing:.13em;color:#087267}select{font:inherit;padding:6px 12px;border:1px solid #8ea2aa;border-radius:5px;background:white;color:inherit}
nav,.summary,.legend{display:flex;flex-wrap:wrap;gap:14px;margin:20px 0}section,article{background:white;padding:20px;border-radius:10px}
article{flex:1 1 140px}b{display:block;font-size:24px}.legend{gap:18px;font-size:14px}.legend i{display:inline-block;width:14px;height:11px;margin-right:5px}
.gen{background:#0d7c70}.upd{background:#4b6bb8}.pub{background:#df8c36}.tok{background:#6248a0}
.row{display:grid;grid-template-columns:42px 1fr;align-items:center;padding:9px 0;border-top:1px solid #e7eded}
.track{display:grid;grid-template-columns:24px 1fr 76px;align-items:center;font-size:13px;gap:4px}.track>div{display:flex;background:#f1f5f5;height:14px}
.track>span:last-child{text-align:right}label{display:grid;gap:4px;font-size:14px}h2{margin:0;font-size:19px}
</style><main>
<small>WEBSHOP ・ QWEN2.5-1.5B ・ 2 × L40S</small>
<h1>在线 GRPO 每一步的时间花在哪</h1>
<p>每张卡独立训练，按任务批配对，轮换哪张卡启用优化。每个柱条代表一次实际更新。悬停可查看阶段耗时。</p>
<nav><label>实验<select id="axis"><option value="rollout">多轮调度</option><option value="publication">权重发布</option></select></label>
<label>比较指标<select id="metric"><option value="iteration_s">整步耗时</option><option value="rollout_s">采样耗时</option><option value="generated">生成 token 数</option></select></label>
<label>敏感性检查<select id="skip"><option value="0">保留所有配对</option></select></label></nav>
<div class="summary" id="summary"></div><section>
<h2 id="heading"></h2><div class="legend" id="legend"></div><div id="chart"></div>
</section><p id="note"></p>
<p>整步计时覆盖采样、训练更新和一次权重发布，排除恢复、落盘和评测。两路的实际生成长度和后续策略会变化。移除一对用于检查敏感性，正式结论使用全部配对。</p>
</main><script>
const data=__DATA__, el=id=>document.getElementById(id)
const parts={rollout_s:['采样','gen'],update_s:['训练更新','upd'],publish_s:['发布','pub'],generated:['生成 token','tok']}
function setOptions(){
 const skip=el('skip')
 skip.length=1
 for(const p of data[el('axis').value])skip.add(new Option('去掉第 '+p.step+' 步',p.step))
 skip.value='0'
 draw()
}
function draw(){
 const axis=el('axis').value,k=el('metric').value
 const rows=data[axis].filter(p=>p.step!==Number(el('skip').value))
 const keys=k==='iteration_s'?['rollout_s','update_s','publish_s']:[k]
 const max=Math.max(...rows.flatMap(x=>x[k]))
 const sum=i=>rows.reduce((s,p)=>s+p[k][i],0)
 const fmt=n=>k==='generated'?n.toLocaleString('zh-CN'):n.toFixed(2)+' s'
 const change=(sum(1)/sum(0)-1)*100
 el('summary').innerHTML=[['A 累计',fmt(sum(0))],['B 累计',fmt(sum(1))],['B 相对 A 变化',(change>0?'+':'')+change.toFixed(2)+'%']].map(([name,val])=>'<article>'+name+'<b>'+val+'</b></article>').join('')
 el('heading').textContent=axis==='rollout'?'A 逐轮同步　 B 独立推进':'A 每次新建　 B 复用共享文件'
 el('legend').innerHTML=keys.map(key=>'<span><i class="'+parts[key][1]+'"></i>'+parts[key][0]+'</span>').join('')
 el('chart').innerHTML=rows.map(p=>'<div class="row"><strong>'+p.step+'</strong><div>'+[0,1].map(i=>'<div class="track"><span>'+['A','B'][i]+'</span><div>'+keys.map(key=>'<span class="'+parts[key][1]+'" title="'+parts[key][0]+' '+fmt(p[key][i])+'" style="width:'+100*p[key][i]/max+'%"></span>').join('')+'</div><span>'+fmt(p[k][i])+'</span></div>').join('')+'</div></div>').join('')
 el('note').textContent='当前展示 '+rows.length+' 对更新。'+(axis==='rollout'?'两组都复用共享文件。':'两组都按轮同步采样。')
}
el('axis').onchange=setOptions
el('metric').onchange=el('skip').onchange=draw
setOptions()
</script></html>"""


def build(paths, out):
    data = {}
    for path in paths:
        d = json.loads((path / "summary.json").read_text())
        data[d["axis"]] = d["pairs"]
    if set(data) != {"publication", "rollout"}:
        raise ValueError("need both experiment types")
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    out.write_text(PAGE.replace("__DATA__", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs=2)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    build(a.paths, a.out)
