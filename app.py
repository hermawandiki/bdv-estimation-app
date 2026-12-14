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
*{box-sizing:border-box}body{margin:0;background:#edf1f4;color:#20303d;font:15px system-ui,sans-serif}main{max-width:1280px;margin:auto;padding:24px}h1{margin:0}h2{font-size:17px;margin:0 0 12px}.sub,small{color:#61717e}.layout{display:grid;grid-template-columns:300px 1fr;gap:16px}.panel,.metric{background:white;border:1px solid #d5dee5;border-radius:8px;padding:18px}label{display:block;margin:12px 0 5px;font-weight:500}input,select,button{width:100%;padding:10px;border:1px solid #bccbd5;border-radius:5px;font:inherit}button{background:#205d78;color:white;cursor:pointer;margin-top:14px;border:0}button.secondary{background:#e7edf2;color:#20303d}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:16px}.metric{padding:12px}.value{font-size:24px;font-weight:650;display:block;margin-top:5px}.chart{margin-bottom:16px}.chart svg{width:100%;height:auto;display:block}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px}.legend span{white-space:nowrap}.status{padding:10px;background:#eef3f6;margin:12px 0;border-radius:5px}.warning{color:#a42620}.normal{color:#187044}#message{color:#a42620;overflow-wrap:anywhere}@media(max-width:850px){.layout{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main><h1>BDV Monitoring</h1><p class="sub">Transformer oil prediction simulation</p><div class="layout"><aside class="panel"><h2>Simulation input</h2><form id="form"><label for="oil">Oil type</label><select id="oil" name="oil">{% for code,label in oils %}<option value="{{code}}">{{label}}</option>{% endfor %}</select><label for="temperature">Temperature (°C)</label><input id="temperature" name="temperature" type="number" step="any" required><label for="moisture">Moisture (ppm)</label><input id="moisture" name="moisture" type="number" min="0" step="any" required><label for="actual">Actual BDV (kV, optional)</label><input id="actual" name="actual" type="number" min="0" step="any"><button id="calculate">Calculate BDV</button></form><p id="message" role="alert"></p><hr><h2>Threshold settings</h2><label for="mt">Maximum moisture (ppm)</label><input id="mt" type="number" min="0" step="any" placeholder="Enter limit"><label for="bt">Minimum BDV (kV)</label><input id="bt" type="number" min="0" step="any" placeholder="Enter limit"><small>Set limits for the selected oil. No standard limits assumed.</small><div id="status" class="status">No readings yet</div><button class="secondary" id="reset">Reset history</button></aside><section><div class="metrics"><div class="metric">Temperature<span class="value" id="vtemp">—</span><small>°C</small></div><div class="metric">Moisture<span class="value" id="vmoist">—</span><small>ppm</small></div><div class="metric">BDV prediction<span class="value" id="vbdv">—</span><small>kV</small></div><div class="metric">Absolute error<span class="value" id="verror">—</span><small>%</small></div></div><div class="panel chart"><h2>Temperature, Moisture &amp; BDV</h2><div class="legend"><span style="color:#d97706">● Temperature (°C)</span><span style="color:#1675c1">● Moisture (ppm)</span><span style="color:#16804a">● BDV (kV)</span><span style="color:#1675c1">┄ Moisture max</span><span style="color:#16804a">┄ BDV min</span></div><svg id="monitor" viewBox="0 0 840 330" role="img" aria-label="Monitoring chart"></svg><small>Three independent Y axes. X axis: simulation reading number.</small></div><div class="panel chart"><h2>Prediction error (%)</h2><svg id="errors" viewBox="0 0 840 260" role="img" aria-label="Absolute percentage error chart"></svg><small>Only readings with actual BDV greater than zero have an error value.</small></div></section></div></main>
<script>
const $=id=>document.getElementById(id), histories={mo:[],neo:[],seo:[]}, limits={mo:{},neo:{},seo:{}};
const colors={temp:'#d97706',moist:'#1675c1',bdv:'#16804a',error:'#a42620'};
const ns='http://www.w3.org/2000/svg';
function node(svg,tag,attrs,text){const n=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.appendChild(n);return n;}
function limit(id){const v=$(id).value;return v!==''&&$(id).validity.valid&&Number.isFinite(Number(v))?Number(v):null;}
function plot(svg,rows,series,H){svg.replaceChildren();const L=112,R=758,T=25,B=H-42;const x=i=>rows.length<=1?(L+R)/2:L+i*(R-L)/(rows.length-1);const line=(x1,y1,x2,y2,c,dash)=>node(svg,'line',{x1,y1,x2,y2,stroke:c,...(dash?{'stroke-dasharray':'6 5'}:{})});const txt=(x,y,t,c='#61717e',anchor='middle')=>node(svg,'text',{x,y,fill:c,'font-size':11,'text-anchor':anchor},t);for(let j=0;j<=5;j++){const y=B-j*(B-T)/5;line(L,y,R,y,'#e1e7ec');}line(L,B,R,B,'#aab8c3');series.forEach((s,k)=>{const vals=rows.map(r=>r[s.key]).filter(Number.isFinite);if(s.threshold!==null&&s.threshold!==undefined)vals.push(s.threshold);let lo=Math.min(0,...vals),hi=Math.max(1,...vals);const y=v=>B-(v-lo)/(hi-lo)*(B-T);const ax=series.length===1?L:k===0?L:k===1?R:52;line(ax,T,ax,B,s.color);for(let j=0;j<=5;j++){const v=lo+j*(hi-lo)/5;txt(ax+(k===1?7:-7),y(v)+4,Number(v.toPrecision(3)),s.color,k===1?'start':'end');}txt(ax,T-10,s.unit,s.color);if(Number.isFinite(s.threshold)){line(L,y(s.threshold),R,y(s.threshold),s.color,true);}let prev=null;rows.forEach((r,i)=>{const v=r[s.key];if(!Number.isFinite(v)){prev=null;return;}const p=[x(i),y(v)];if(prev)line(...prev,...p,s.color);const dot=node(svg,'circle',{cx:p[0],cy:p[1],r:3,fill:s.color});node(dot,'title',{},`${s.key}: ${v.toFixed(2)} ${s.unit}`);prev=p;});});const stride=Math.max(1,Math.ceil(rows.length/10));rows.forEach((r,i)=>{if(i%stride===0||i===rows.length-1)txt(x(i),B+18,r.n);});txt((L+R)/2,H-5,'Reading number');if(!rows.length||!series.some(s=>rows.some(r=>Number.isFinite(r[s.key]))))txt((L+R)/2,(T+B)/2,'No data available');}
function render(){const oil=$('oil').value,rows=histories[oil],r=rows.at(-1),mt=limit('mt'),bt=limit('bt');for(const [id,key] of [['vtemp','temp'],['vmoist','moist'],['vbdv','bdv'],['verror','error']])$(id).textContent=r&&Number.isFinite(r[key])?r[key].toFixed(2):'—';let warnings=[];if(r&&mt!==null&&r.moist>mt)warnings.push('High moisture');if(r&&bt!==null&&r.bdv<bt)warnings.push('Low BDV');$('status').textContent=!r?'No readings yet':warnings.length?'WARNING: '+warnings.join(' / '):mt===null||bt===null?'Thresholds not fully configured':'Within configured limits';$('status').className='status '+(warnings.length?'warning':r&&mt!==null&&bt!==null?'normal':'');plot($('monitor'),rows,[{key:'temp',unit:'°C',color:colors.temp},{key:'moist',unit:'ppm',color:colors.moist,threshold:mt},{key:'bdv',unit:'kV',color:colors.bdv,threshold:bt}],330);plot($('errors'),rows,[{key:'error',unit:'%',color:colors.error}],260);}
$('form').addEventListener('submit',async e=>{e.preventDefault();const data=new FormData(e.target),oil=data.get('oil');$('calculate').disabled=true;$('message').textContent='';try{const response=await fetch('/api/predict',{method:'POST',body:data});const r=await response.json();if(!response.ok)throw Error(r.error);const rows=histories[oil];r.n=(rows.at(-1)?.n||0)+1;rows.push(r);if(rows.length>200)rows.shift();render();}catch(err){$('message').textContent=err.message;}finally{$('calculate').disabled=false;}});
for(const id of ['mt','bt'])$(id).addEventListener('input',()=>{limits[$('oil').value][id]=$(id).value;render();});$('oil').addEventListener('change',()=>{for(const id of ['mt','bt'])$(id).value=limits[$('oil').value][id]||'';$('message').textContent='';render();});$('reset').addEventListener('click',()=>{histories[$('oil').value]=[];render();});render();
</script></body></html>"""

@app.get('/')
def index():
    return render_template_string(HTML_PAGE, oils=[(c,l) for c,(l,_) in OILS.items()])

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
        return jsonify(temp=temp, moist=moist, bdv=bdv, actual=actual, error=error)
    except Exception as e:
        return jsonify(error=f'Prediction failed: {e}'), 500

if __name__ == "__main__":
    for msg in LOAD_ERRORS.values():
        print("WARNING:", msg)
    app.run(host="0.0.0.0", port=5000, debug=False)