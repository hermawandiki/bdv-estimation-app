import os
import pickle
import math

import pandas as pd
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# kode -> (nama tampilan, file model)
OILS = {
    "mo": ("Mineral Oil", "model_mo.pkl"),
    "neo": ("Natural Ester Oil", "model_neo.pkl"),
    "seo": ("Synthetic Ester Oil", "model_seo.pkl"),
}


# User-defined simulation limits (ppm and kV).
LIMITS = {
    "mo": {"water_good": 30, "water_max": 40, "bdv_min": 30, "bdv_good": 40},
    "neo": {"water_good": 200, "water_max": 400, "bdv_min": 30, "bdv_good": 40},
    "seo": {"water_good": 200, "water_max": 400, "bdv_min": 30, "bdv_good": 40},
}


def assess(oil, moist, bdv):
    lim = LIMITS[oil]
    water = "GOOD" if moist < lim["water_good"] else "POOR" if moist > lim["water_max"] else "FAIR"
    voltage = "GOOD" if bdv > lim["bdv_good"] else "POOR" if bdv < lim["bdv_min"] else "FAIR"
    overall = "POOR" if "POOR" in (water, voltage) else "FAIR" if "FAIR" in (water, voltage) else "GOOD"
    return dict(water_status=water, bdv_status=voltage, overall=overall,
                maintenance=overall == "POOR")


def pick_model(obj):
    if hasattr(obj, "predict"):
        return obj
    if isinstance(obj, dict):
        if hasattr(obj.get("model"), "predict"):
            return obj["model"]
        if isinstance(obj.get("models"), dict):
            for m in obj["models"].values():
                if hasattr(m, "predict"):
                    return m
        for m in obj.values():
            if hasattr(m, "predict"):
                return m
    raise ValueError("No model (object with .predict) found in the pkl file")


# Muat semua model saat start. File yang hilang/rusak dicatat, bukan mematikan app.
MODELS = {}
LOAD_ERRORS = {}
for code, (label, filename) in OILS.items():
    try:
        with open(os.path.join(BASE_DIR, filename), "rb") as f:
            MODELS[code] = pick_model(pickle.load(f))
    except Exception as e:
        LOAD_ERRORS[code] = f"Failed to load {filename}: {e}"


def predict_bdv(model, temp, moist):
    feats = {"temp": temp, "moisture": moist, "interaction": temp * moist}

    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        cols = [str(c) for c in names]
    else:
        n = getattr(model, "n_features_in_", 2)
        cols = ["temp", "moisture", "interaction"][:n]

    missing = [c for c in cols if c not in feats]
    if missing:
        raise ValueError(f"Unknown features: {missing}")

    row = [feats[c] for c in cols]
    X = pd.DataFrame([row], columns=cols) if names is not None else [row]
    return float(model.predict(X)[0])


HTML_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>BDV Monitoring</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf1f4;color:#20303d;font:15px system-ui,sans-serif}main{max-width:1280px;margin:auto;padding:24px}h1{margin:0}h2{font-size:17px;margin:0 0 12px}.sub,small{color:#61717e}.layout{display:grid;grid-template-columns:300px 1fr;gap:16px}.panel,.metric{background:white;border:1px solid #d5dee5;border-radius:8px;padding:18px}label{display:block;margin:12px 0 5px;font-weight:500}input,select,button{width:100%;padding:10px;border:1px solid #bccbd5;border-radius:5px;font:inherit}button{background:#205d78;color:white;cursor:pointer;margin-top:14px;border:0}button.secondary{background:#e7edf2;color:#20303d}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:16px}.metric{padding:12px}.value{font-size:24px;font-weight:650;display:block;margin-top:5px}.chart{margin-bottom:16px}.chart svg{width:100%;height:auto;display:block}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px}.legend span{white-space:nowrap}.status{padding:10px;background:#eef3f6;margin:12px 0;border-radius:5px}.condition{display:block;font-weight:700;margin-top:8px}.good{color:#187044}.fair{color:#946000}.poor{color:#a42620}.status.poor{background:#fde8e7}.status.fair{background:#fff3cf}.status.good{background:#e5f5e9}.warning{color:#a42620}.normal{color:#187044}#message{color:#a42620;overflow-wrap:anywhere}@media(max-width:850px){.layout{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}}

.status{--led:#94a3b8;display:flex;align-items:center;gap:20px;padding:22px 24px;margin:0 0 16px;border:2px solid var(--led);border-left-width:8px;border-radius:8px;color:#475569;background:#f1f5f9}
.status.good{--led:#22c55e;color:#14532d;background:#e5f5e9}.status.fair{--led:#eab308;color:#854d0e;background:#fff3cf}.status.poor{--led:#ef4444;color:#991b1b;background:#fde8e7}
.status-led{flex:0 0 28px;width:28px;height:28px;border-radius:50%;background:var(--led);border:2px solid rgba(0,0,0,.12);box-shadow:0 0 12px var(--led),inset 0 3px 5px rgba(255,255,255,.6)}
.status-caption{font-size:12px;font-weight:700;letter-spacing:1.2px;margin-bottom:5px}#statusText{display:block;font-size:clamp(18px,2.5vw,28px);font-weight:900;line-height:1.2;overflow-wrap:anywhere}.status.poor .status-led{animation:alarm-pulse 1.3s ease-in-out infinite}@keyframes alarm-pulse{50%{box-shadow:0 0 24px 7px var(--led);opacity:.65}}@media(prefers-reduced-motion:reduce){.status.poor .status-led{animation:none}}
</style></head><body><main><h1>BDV Monitoring</h1><p class="sub">Transformer oil prediction simulation</p><div class="layout"><aside class="panel"><h2>Simulation input</h2><form id="form"><label for="oil">Oil type</label><select id="oil" name="oil">{% for code,label in oils %}<option value="{{code}}">{{label}}</option>{% endfor %}</select><label for="temperature">Temperature (°C)</label><input id="temperature" name="temperature" type="number" step="any" required><label for="moisture">Moisture (ppm)</label><input id="moisture" name="moisture" type="number" min="0" step="any" required><label for="actual">Actual BDV (kV, optional)</label><input id="actual" name="actual" type="number" min="0" step="any"><button id="calculate">Calculate BDV</button></form><p id="message" role="alert"></p><hr><h2>Oil-specific thresholds</h2><label for="mt">Maximum water content (ppm)</label><input id="mt" type="number" min="0" step="any" readonly><label for="bt">Minimum BDV (kV)</label><input id="bt" type="number" min="0" step="any" readonly><small>Limits automatically follow the selected oil type. User-defined simulation criteria.</small><button class="secondary" id="reset">Reset history</button></aside><section><div id="status" class="status" role="status" aria-live="polite"><span class="status-led" aria-hidden="true"></span><div><div class="status-caption">TRANSFORMER CONDITION</div><strong id="statusText">NO READINGS YET</strong></div></div><div class="metrics"><div class="metric">Temperature<span class="value" id="vtemp">—</span><small>°C</small></div><div class="metric">Water content<span class="value" id="vmoist">—</span><small>ppm</small><span id="waterStatus" class="condition">—</span></div><div class="metric">BDV prediction<span class="value" id="vbdv">—</span><small>kV</small><span id="bdvStatus" class="condition">—</span></div><div class="metric">Absolute error<span class="value" id="verror">—</span><small>%</small></div></div><div class="panel chart"><h2>Temperature, Moisture &amp; BDV</h2><div class="legend"><span style="color:#d97706">● Temperature (°C)</span><span style="color:#1675c1">● Moisture (ppm)</span><span style="color:#16804a">● BDV (kV)</span><span style="color:#1675c1">┄ Water content max</span><span style="color:#16804a">┄ BDV min</span><span style="color:#61717e">··· GOOD / FAIR boundary</span></div><svg id="monitor" viewBox="0 0 840 330" role="img" aria-label="Monitoring chart"></svg><small>Three independent Y axes. X axis: simulation reading number.</small></div><div class="panel chart"><h2>Prediction error (%)</h2><svg id="errors" viewBox="0 0 840 260" role="img" aria-label="Absolute percentage error chart"></svg><small>Only readings with actual BDV greater than zero have an error value.</small></div></section></div></main>
<script>
const $=id=>document.getElementById(id), histories={mo:[],neo:[],seo:[]}, limits={{ limits | tojson }};
const colors={temp:'#d97706',moist:'#1675c1',bdv:'#16804a',error:'#a42620'};
const ns='http://www.w3.org/2000/svg';
function node(svg,tag,attrs,text){const n=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.appendChild(n);return n;}
function limit(id){const v=$(id).value;return v!==''&&$(id).validity.valid&&Number.isFinite(Number(v))?Number(v):null;}
function plot(svg,rows,series,H){svg.replaceChildren();const L=112,R=758,T=25,B=H-42;const x=i=>rows.length<=1?(L+R)/2:L+i*(R-L)/(rows.length-1);const line=(x1,y1,x2,y2,c,dash)=>node(svg,'line',{x1,y1,x2,y2,stroke:c,...(dash?{'stroke-dasharray':'6 5'}:{})});const txt=(x,y,t,c='#61717e',anchor='middle')=>node(svg,'text',{x,y,fill:c,'font-size':11,'text-anchor':anchor},t);for(let j=0;j<=5;j++){const y=B-j*(B-T)/5;line(L,y,R,y,'#e1e7ec');}line(L,B,R,B,'#aab8c3');series.forEach((s,k)=>{const vals=rows.map(r=>r[s.key]).filter(Number.isFinite);for(const v of [s.threshold,s.goodBoundary])if(Number.isFinite(v))vals.push(v);let lo=Math.min(0,...vals),hi=Math.max(1,...vals);const y=v=>B-(v-lo)/(hi-lo)*(B-T);const ax=series.length===1?L:k===0?L:k===1?R:52;line(ax,T,ax,B,s.color);for(let j=0;j<=5;j++){const v=lo+j*(hi-lo)/5;txt(ax+(k===1?7:-7),y(v)+4,Number(v.toPrecision(3)),s.color,k===1?'start':'end');}txt(ax,T-10,s.unit,s.color);if(Number.isFinite(s.threshold)){line(L,y(s.threshold),R,y(s.threshold),s.color,true);txt(R-5,y(s.threshold)-5,`${s.threshold} ${s.unit} limit`,s.color,'end');}if(Number.isFinite(s.goodBoundary)){node(svg,'line',{x1:L,y1:y(s.goodBoundary),x2:R,y2:y(s.goodBoundary),stroke:s.color,'stroke-dasharray':'2 5'});txt(L+5,y(s.goodBoundary)-5,`${s.goodBoundary} ${s.unit} GOOD/FAIR`,s.color,'start');}let prev=null;rows.forEach((r,i)=>{const v=r[s.key];if(!Number.isFinite(v)){prev=null;return;}const p=[x(i),y(v)];if(prev)line(...prev,...p,s.color);const dot=node(svg,'circle',{cx:p[0],cy:p[1],r:3,fill:s.color});node(dot,'title',{},`${s.key}: ${v.toFixed(2)} ${s.unit}`);prev=p;});});const stride=Math.max(1,Math.ceil(rows.length/10));rows.forEach((r,i)=>{if(i%stride===0||i===rows.length-1)txt(x(i),B+18,r.n);});txt((L+R)/2,H-5,'Reading number');if(!rows.length||!series.some(s=>rows.some(r=>Number.isFinite(r[s.key]))))txt((L+R)/2,(T+B)/2,'No data available');}
function render(){
 const oil=$('oil').value,rows=histories[oil],r=rows.at(-1),lim=limits[oil];
 $('mt').value=lim.water_max; $('bt').value=lim.bdv_min;
 for(const [id,key] of [['vtemp','temp'],['vmoist','moist'],['vbdv','bdv'],['verror','error']])$(id).textContent=r&&Number.isFinite(r[key])?r[key].toFixed(2):'—';
 for(const [id,key] of [['waterStatus','water_status'],['bdvStatus','bdv_status']]){const v=r?.[key];$(id).textContent=v||'—';$(id).className='condition '+(v||'').toLowerCase();}
 $('statusText').textContent=!r?'NO READINGS YET':r.maintenance?'TRANSFORMER NEED MAINTENANCE':'TRANSFORMER STATUS: '+r.overall;
 $('status').className='status '+(r?.overall||'').toLowerCase();
 plot($('monitor'),rows,[{key:'temp',unit:'°C',color:colors.temp},{key:'moist',unit:'ppm',color:colors.moist,threshold:lim.water_max,goodBoundary:lim.water_good},{key:'bdv',unit:'kV',color:colors.bdv,threshold:lim.bdv_min,goodBoundary:lim.bdv_good}],330);
 plot($('errors'),rows,[{key:'error',unit:'%',color:colors.error}],260);
}
$('form').addEventListener('submit',async e=>{e.preventDefault();const data=new FormData(e.target),oil=data.get('oil');$('calculate').disabled=true;$('message').textContent='';try{const response=await fetch('/api/predict',{method:'POST',body:data});const r=await response.json();if(!response.ok)throw Error(r.error);const rows=histories[oil];r.n=(rows.at(-1)?.n||0)+1;rows.push(r);if(rows.length>200)rows.shift();render();}catch(err){$('message').textContent=err.message;}finally{$('calculate').disabled=false;}});
$('oil').addEventListener('change',()=>{$('message').textContent='';render();});$('reset').addEventListener('click',()=>{histories[$('oil').value]=[];render();});render();
</script></body></html>"""

@app.get('/')
def index():
    return render_template_string(HTML_PAGE, oils=[(c,l) for c,(l,_) in OILS.items()], limits=LIMITS)

@app.post('/api/predict')
def api_predict():
    oil = request.form.get('oil', 'mo')
    if oil not in OILS:
        return jsonify(error='Invalid oil type.'), 400
    try:
        temp = float(request.form.get('temperature', ''))
        moist = float(request.form.get('moisture', ''))
        raw = request.form.get('actual', '').strip()
        actual = float(raw) if raw else None
        if not all(math.isfinite(v) for v in [temp, moist] + ([actual] if actual is not None else [])) or moist < 0 or (actual is not None and actual < 0):
            raise ValueError()
    except ValueError:
        return jsonify(error='Enter valid finite numbers; moisture and actual BDV must be nonnegative.'), 400
    if oil not in MODELS:
        return jsonify(error=LOAD_ERRORS.get(oil, 'Model is not available.')), 503
    try:
        bdv = predict_bdv(MODELS[oil], temp, moist)
        if not math.isfinite(bdv):
            raise ValueError('Non-finite prediction')
        error = abs((actual-bdv)/actual)*100 if actual is not None and actual > 0 else None
        if error is not None and not math.isfinite(error):
            raise ValueError('Non-finite error')
        return jsonify(temp=temp, moist=moist, bdv=bdv, actual=actual, error=error, **assess(oil, moist, bdv))
    except Exception as e:
        return jsonify(error=f'Prediction failed: {e}'), 500

if __name__ == "__main__":
    for msg in LOAD_ERRORS.values():
        print("WARNING:", msg)
    app.run(host="0.0.0.0", port=5000, debug=False)