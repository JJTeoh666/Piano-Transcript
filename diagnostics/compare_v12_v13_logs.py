"""Snapshot saved V12+ histories (excluding V13.6); no training/inference or checkpoint writes."""
import csv, json, re, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path("diagnostics/training-comparison-2026-10-31")
OUT.mkdir(exist_ok=True)
def key(v): return tuple(map(int,v.split(".")))
def ema(values,span=5):
    out=[]
    for v in values: out.append(v if not out else 2/(span+1)*v+(1-2/(span+1))*out[-1])
    return out
series={}; summaries=[]; errors=[]; metadata={}
for path in sorted(Path("checkpoints").glob("piano-v*.history.jsonl")):
    match=re.fullmatch(r"piano-v((?:12|13)(?:\.\d+)?)\.history\.jsonl",path.name)
    if not match or match[1]=="13.6": continue
    v=match[1]; rows=[]
    # Read once so actively appended histories cannot yield mixed snapshots.
    blob=path.read_bytes()
    for line_no,line in enumerate(blob.splitlines(),1):
        if not line.strip():continue
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: errors.append(dict(file=str(path),line=line_no,reason="incomplete/invalid JSON; excluded"))
    if not rows:continue
    flat=[]; segment=1; previous=None
    for r in rows:
        if previous and (r["epoch"]<=previous["epoch"] or r.get("seed")!=previous.get("seed")): segment+=1
        validation=r["validation"]
        flat.append(dict(version=v,segment=segment,epoch=r["epoch"],loss=validation["loss"],
            frame_bce=validation.get("frame_bce"),avgf_loss=validation.get("avgf_loss"),
            avgf_data_loss=validation.get("avgf_data_loss"),avgf_prior_loss=validation.get("avgf_prior_loss"),
            train_frame_bce=r.get("train_frame_bce"),train_total=r["train_loss"],
            note_f1=validation.get("note_f1"),onset_f1=validation.get("onset_f1"),
            frame_precision=validation.get("precision"),frame_recall=validation.get("recall"),
            lr=r["lr"],hours=sum(x.get("epoch_seconds",0) for x in rows[:len(flat)+1])/3600,
            optimizer_steps=r.get("optimizer_steps"),batch_size=r.get("batch_size"),
            accumulation_steps=r.get("accumulation_steps")))
        previous=r
    series[v]=flat
    ck=Path("checkpoints")/f"piano-v{v}.last.pt"
    saved=torch.load(ck,map_location="cpu",weights_only=True) if ck.exists() else {}
    tc=saved.get("training_config",{})
    metadata[v]={"checkpoint_epoch":saved.get("epoch"),"validation_signature":saved.get("validation_signature"),
       "model_config":saved.get("model_config"),"training_config":tc,
       "event_policy":saved.get("event_policy"),"history_sha256":hashlib.sha256(blob).hexdigest(),
       "history_bytes":len(blob),"segments":segment,"seed_values":sorted(set(r.get("seed",0) for r in rows))}
    best=min(flat,key=lambda r:r["avgf_loss"]); bl=min(flat,key=lambda r:r["loss"])
    bnote=max(flat,key=lambda r:r["note_f1"]); last=flat[-1]
    bce=[r for r in flat if r["frame_bce"] is not None]
    at50=next((r for r in flat if r["epoch"]==50),None)
    summaries.append(dict(version=v,epochs=len(flat),last_epoch=last["epoch"],segments=segment,
      best_avgf=best["avgf_loss"],avgf_best_epoch=best["epoch"],last_avgf=last["avgf_loss"],
      best_loss=bl["loss"],loss_best_epoch=bl["epoch"],last_loss=last["loss"],
      best_frame_bce=min(r["frame_bce"] for r in bce) if bce else None,
      best_note_f1=bnote["note_f1"],note_best_epoch=bnote["epoch"],note_at_avgf_best=best["note_f1"],
      onset_at_avgf_best=best["onset_f1"],avgf_at50=at50["avgf_loss"] if at50 else None,
      note_at50=at50["note_f1"] if at50 else None,last_train_bce=last["train_frame_bce"],
      last_val_bce=last["frame_bce"],total_logged_hours=last["hours"],final_lr=last["lr"],
      fixed_thresholds=tc.get("fixed_thresholds"),target_mode=saved.get("event_policy",{}).get("event_target_mode","binary_two_frame"),
      signature=saved.get("validation_signature"),last_frame_precision=last["frame_precision"],last_frame_recall=last["frame_recall"],
      lr_reductions=[r["epoch"] for prev,r in zip(flat,flat[1:]) if r["lr"]<prev["lr"]]))
    del saved
versions=sorted(series,key=key);summaries.sort(key=lambda r:key(r["version"]))
for filename,rows in (("epochs.csv",[r for v in versions for r in series[v]]),("summary.csv",summaries)):
    with (OUT/filename).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(OUT/"analysis.json").write_text(json.dumps(dict(date="2026-10-31",excluded=["13.6"],missing=["12.8"],
    series=series,summary=summaries,checkpoint_metadata=metadata,parse_errors=errors),indent=2),encoding="utf-8")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
colors={v:plt.get_cmap("tab20")(i) for i,v in enumerate(versions)}
fig,axes=plt.subplots(2,2,figsize=(17,11),layout="constrained")
settings=[("loss",versions,"Logged validation loss (batch-mean frame BCE)",None),
("frame_bce",versions,"Element-weighted frame BCE: late-loss detail",(.065,.18)),
("avgf_loss",[v for v in versions if key(v)<(12,3)],"AvgF: binary event targets (V12 to V12.2)",None),
("avgf_loss",[v for v in versions if key(v)>=(12,3)],"AvgF: triangular event targets (V12.3 onward)",None)]
for ax,(metric,vs,title,ylim) in zip(axes.flat,settings):
    for v in vs:
        rows=[r for r in series[v] if r[metric] is not None]
        for seg in sorted(set(r["segment"] for r in rows)):
            group=[r for r in rows if r["segment"]==seg]
            x=[r["epoch"] for r in group]; y=[r[metric] for r in group]
            ax.plot(x,y,color=colors[v],alpha=.14,lw=.7)
            ax.plot(x,ema(y),color=colors[v],lw=1.7,label="V"+v if seg==1 else None,
                    linestyle="--" if metadata[v]["training_config"].get("fixed_thresholds") else "-")
        b=min(rows,key=lambda r:r[metric]);ax.scatter(b["epoch"],b[metric],s=18,color=colors[v],zorder=4)
    ax.set(title=title,xlabel="Epoch (resume numbering retained)",ylabel="Loss (lower is better)")
    ax.grid(alpha=.18)
    if ylim:ax.set_ylim(*ylim)
    ax.legend(ncol=3,fontsize=8,frameon=False)
fig.suptitle("Saved validation trends | V12–V13.5 | V13.6 excluded",fontsize=20)
fig.supxlabel("Faint: raw epochs · Bold: EMA span 5 · Dot: raw minimum · Dashed: fixed-threshold runs. Training budgets/data differ.",fontsize=10)
fig.savefig(OUT/"validation-overview.png",dpi=160);plt.close(fig)
fig,axes=plt.subplots(5,3,figsize=(15,17),layout="constrained",sharey=True)
for ax,v in zip(axes.flat,versions):
    rows=series[v];x=[r["epoch"] for r in rows];y=[r["loss"] for r in rows]
    ax.plot(x,y,color=colors[v],alpha=.3,lw=.8);ax.plot(x,ema(y),color=colors[v],lw=2)
    b=min(rows,key=lambda r:r["loss"]);ax.scatter(b["epoch"],b["loss"],s=22,color="#111827")
    ax.set(title=f"V{v} | minimum {b['loss']:.4f} at epoch {b['epoch']}",xlabel="Epoch",ylabel="Validation loss",ylim=(0,.55))
    ax.grid(alpha=.16)
fig.suptitle("Validation loss: individual model trends (same vertical scale)",fontsize=18)
fig.supxlabel("Raw lines + EMA span 5; dots mark raw minima. Loss is frame BCE, not the full training objective.")
fig.savefig(OUT/"validation-per-model.png",dpi=150);plt.close(fig)
# Offline interactive chart; all data embedded, no network assets.
payload=json.dumps(series,separators=(",",":"))
html="""<!doctype html><meta charset=utf-8><title>Piano training comparison</title>
<style>body{font:16px system-ui;max-width:1250px;margin:30px auto;padding:0 20px;background:#f7f8fa;color:#182638}h1{font-size:30px}section{padding:18px;background:white;border:1px solid #dde3ec;border-radius:12px;margin:14px 0}label{display:inline-block;margin:6px}canvas{width:100%;height:520px}select,input,button{font:inherit}small{color:#526378}#tip{min-height:26px}a{color:#125f89}</style>
<h1>Piano model validation trends</h1><p>V12–V13.5 · Snapshot 31 October 2026 · V13.6 excluded · V12.8 log unavailable</p>
<section><label>Metric <select id=metric><option value=loss>Logged validation loss</option><option value=frame_bce>Element-weighted frame BCE</option><option value=avgf_loss>Validation AvgF loss</option><option value=note_f1>Decoded note F1 (higher is better)</option><option value=onset_f1>Onset F1 (higher is better)</option></select></label>
<label>Horizontal axis <select id=xaxis><option value=epoch>Epoch</option><option value=hours>Logged training + validation hours</option></select></label>
<label>Maximum epoch <input id=limit type=number value=300 min=1 max=300 style=width:65px></label><label><input id=smooth type=checkbox checked>EMA span 5</label><button id=all>All</button><button id=none>None</button><div id=models></div></section>
<section><canvas id=chart></canvas><div id=tip></div></section><section><b>Read the comparison carefully</b><p>AvgF target policy changes at V12.3. V13.1 onward has fixed 0.5 thresholds; earlier versions learn them. Different seeds, data inventories, training budgets and batch sizes prevent a controlled architecture ranking. Validation loss is unweighted frame BCE averaged by batch; frame_bce weights every frame/key element. Dots mark raw minima. Nothing has been retrained or recalibrated.</p><a href=summary.csv>Summary CSV</a> · <a href=epochs.csv>All epoch values</a> · <a href=validation-per-model.png>Individual plots</a> · <a href=report.md>Findings</a></section>
<script>const data=PAYLOAD;const palette=['#1f77b4','#aec7e8','#ff7f0e','#ffbb78','#2ca02c','#98df8a','#d62728','#ff9896','#9467bd','#c5b0d5','#8c564b','#c49c94','#e377c2','#f7b6d2','#7f7f7f'];const metric=document.getElementById('metric'),xaxis=document.getElementById('xaxis'),limit=document.getElementById('limit'),smooth=document.getElementById('smooth'),models=document.getElementById('models'),chart=document.getElementById('chart'),tip=document.getElementById('tip');const versions=Object.keys(data).sort((a,b)=>parseFloat(a)-parseFloat(b));let enabled=new Set(versions),points=[];
versions.forEach((v,i)=>{let l=document.createElement('label');l.style.color=palette[i];let c=document.createElement('input');c.type='checkbox';c.checked=true;c.onchange=()=>{c.checked?enabled.add(v):enabled.delete(v);draw()};l.append(c,'V'+v);models.append(l)});
function draw(){let can=document.getElementById('chart'),W=can.clientWidth,H=520,dpr=devicePixelRatio||1;can.width=W*dpr;can.height=H*dpr;let c=can.getContext('2d');c.scale(dpr,dpr);c.clearRect(0,0,W,H);let metric=document.getElementById('metric').value,xkey=xaxis.value,maxEpoch=+limit.value,lines=[];points=[];
versions.forEach((v,i)=>{if(!enabled.has(v))return;let rows=data[v].filter(r=>r.epoch<=maxEpoch&&Number.isFinite(r[metric]));let last,seg;let xy=rows.map(r=>{if(seg!==r.segment)last=undefined;seg=r.segment;last=last===undefined?r[metric]:last*2/3+r[metric]/3;return {x:r[xkey],y:smooth.checked?last:r[metric],raw:r[metric],epoch:r.epoch,seg:r.segment,v}});if(xy.length)lines.push({v,color:palette[i],xy})});let allp=lines.flatMap(l=>l.xy);if(!allp.length)return;let xmax=Math.max(...allp.map(p=>p.x),1),ymin=Math.min(...allp.map(p=>p.y)),ymax=Math.max(...allp.map(p=>p.y));let pad=Math.max(.005,(ymax-ymin)*.07);ymin=Math.max(0,ymin-pad);ymax+=pad;let L=65,R=W-20,T=25,B=H-55,X=x=>L+x/xmax*(R-L),Y=y=>B-(y-ymin)/(ymax-ymin)*(B-T);c.font='12px system-ui';for(let i=0;i<=5;i++){let y=T+(B-T)*i/5;c.strokeStyle='#e7ebf1';c.beginPath();c.moveTo(L,y);c.lineTo(R,y);c.stroke();c.fillStyle='#526378';c.fillText((ymax-(ymax-ymin)*i/5).toFixed(3),8,y+4);let x=L+(R-L)*i/5;c.fillText((xmax*i/5).toFixed(xkey==='hours'?1:0),x-9,B+22)}c.fillText(xkey==='hours'?'Logged hours':'Epoch',W/2,B+44);lines.forEach(l=>{c.strokeStyle=l.color;c.lineWidth=2;c.beginPath();l.xy.forEach((p,i)=>{if(!i||p.seg!==l.xy[i-1].seg)c.moveTo(X(p.x),Y(p.y));else c.lineTo(X(p.x),Y(p.y));points.push({...p,px:X(p.x),py:Y(p.y)})});c.stroke();let b=l.xy.reduce((a,b)=>(metric.endsWith("f1")?b.raw>a.raw:b.raw<a.raw)?b:a);c.beginPath();c.arc(X(b.x),Y(b.y),3,0,7);c.fillStyle=l.color;c.fill()})}
[metric,xaxis,limit,smooth].forEach(e=>e.onchange=draw);document.getElementById('all').onclick=()=>{enabled=new Set(versions);document.querySelectorAll('#models input').forEach(c=>c.checked=true);draw()};document.getElementById('none').onclick=()=>{enabled.clear();document.querySelectorAll('#models input').forEach(c=>c.checked=false);draw()};chart.onmousemove=e=>{let b=chart.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;let p=points.reduce((a,p)=>!a||Math.hypot(p.px-x,p.py-y)<Math.hypot(a.px-x,a.py-y)?p:a,null);tip.textContent=p?`V${p.v} | epoch ${p.epoch} | raw ${p.raw.toFixed(6)} | plotted ${p.y.toFixed(6)}`:''};window.onresize=draw;draw();</script>"""
(OUT/"comparison.html").write_text(html.replace("PAYLOAD",payload),encoding="utf-8")
for s in summaries:
 print(s['version'],'bestAvgF',round(s['best_avgf'],5),'e',s['avgf_best_epoch'],'maxNote',round(s['best_note_f1'],4),'e',s['note_best_epoch'],'at50',round(s['avgf_at50'],4),'signature',str(s['signature'])[:10],'fixed',s['fixed_thresholds'],'LR drops',s['lr_reductions'])
print('Output',OUT,'models',len(versions),'epochs',sum(map(len,series.values())),'parse_errors',errors)
