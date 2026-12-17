import os
import pickle
import math
from io import BytesIO
from datetime import datetime, timezone
from openpyxl import Workbook, load_workbook

import pandas as pd
from flask import Flask, render_template_string, request, jsonify, send_file

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# [5] MODEL DECLARATION

# Radial Basis Function Neural Network (RBFNN)
class RBFNNRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_centers=20, gamma=1.0, alpha=1e-3, random_state=42):
        self.n_centers = n_centers
        self.gamma = gamma
        self.alpha = alpha
        self.random_state = random_state

    def _rbf(self, X):
        d2 = ((X[:, None, :] - self.centers_[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-self.gamma * d2)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        k = min(int(self.n_centers), len(X))
        self.kmeans_ = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        self.centers_ = self.kmeans_.fit(X).cluster_centers_
        H = self._rbf(X)
        self.output_ = Ridge(alpha=self.alpha).fit(H, y)
        return self

    def predict(self, X):
        return self.output_.predict(self._rbf(np.asarray(X, dtype=float)))

# Generalized Regression Neural Network (GRNN)
class GRNNRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, sigma=0.5):
        self.sigma = sigma

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        d2 = ((X[:, None, :] - self.X_train_[None, :, :]) ** 2).sum(axis=2)
        w = np.exp(-d2 / (2.0 * self.sigma ** 2))
        denominator = w.sum(axis=1)
        denominator = np.maximum(denominator, 1e-12)
        return (w @ self.y_train_) / denominator

# Extreme Learning Machine (ELM)
class ELMRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_hidden=100, alpha=1e-3, random_state=42):
        self.n_hidden = n_hidden
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.W_ = rng.normal(0, 1, size=(X.shape[1], self.n_hidden))
        self.b_ = rng.normal(0, 1, size=(self.n_hidden,))
        H = np.tanh(X @ self.W_ + self.b_)
        self.output_ = Ridge(alpha=self.alpha).fit(H, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        H = np.tanh(X @ self.W_ + self.b_)
        return self.output_.predict(H)

# Deep Neural Network (DNN) & Cascade-Forward Neural Network (CFNN)
class KerasTabularRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, architecture="dnn", epochs=150, batch_size=32,
                 learning_rate=0.001, patience=15, random_state=42, verbose=0):
        self.architecture = architecture
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        self.x_scaler_ = StandardScaler()
        self.y_scaler_ = StandardScaler()
        Xs = self.x_scaler_.fit_transform(X).astype(np.float32)
        ys = self.y_scaler_.fit_transform(y).astype(np.float32)

        inp = keras.Input(shape=(Xs.shape[1],), name="input")
        if self.architecture == "dnn":
            x = layers.Dense(64, activation="leaky_relu")(inp)
            x = layers.Dense(32, activation="leaky_relu")(x)
            x = layers.Dense(16, activation="leaky_relu")(x)
        elif self.architecture == "cfnn":
            h1 = layers.Dense(32, activation="leaky_relu")(inp)
            c1 = layers.Concatenate()([inp, h1])
            h2 = layers.Dense(16, activation="leaky_relu")(c1)
            c2 = layers.Concatenate()([inp, h1, h2])
            x = layers.Dense(8, activation="leaky_relu")(c2)
        else:
            raise ValueError("architecture harus 'dnn' atau 'cfnn'.")

        out = layers.Dense(1, activation="linear")(x)
        self.model_ = keras.Model(inputs=inp, outputs=out)
        self.model_.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mse"
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=self.patience,
            restore_best_weights=True
        )
        self.model_.fit(
            Xs, ys, epochs=self.epochs, batch_size=self.batch_size,
            validation_split=0.15, callbacks=[early_stop],
            verbose=self.verbose, shuffle=True
        )
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        Xs = self.x_scaler_.transform(X).astype(np.float32)
        pred_scaled = self.model_.predict(Xs, verbose=0)
        return self.y_scaler_.inverse_transform(pred_scaled).ravel()


class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        custom = {c.__name__: c for c in (GRNNRegressor, RBFNNRegressor, ELMRegressor, KerasTabularRegressor)}
        if module == "__main__" and name in custom:
            return custom[name]
        return super().find_class(module, name)


class NumpyDNNRegressor:
    def __init__(self, filename):
        with np.load(filename, allow_pickle=False) as z:
            self.architecture = str(z['architecture'].item()).lower()
            if self.architecture not in ('dnn', 'cfnn'):
                raise ValueError(f'Unsupported architecture: {self.architecture}')
            self.x_mean = z['x_mean'].ravel()
            self.x_scale = z['x_scale'].ravel()
            self.y_mean = z['y_mean']
            self.y_scale = z['y_scale']
            self.n_features_in_ = len(self.x_mean)
            if self.n_features_in_ not in (2, 3):
                raise ValueError('Expected 2 or 3 input features')
            self.feature_names_in_ = np.array(['temp', 'moisture', 'interaction'][:self.n_features_in_])
            if 'input_features' in z:
                self.feature_names_in_ = z['input_features'].astype(str).ravel()
                if self.n_features_in_ == 2 and self.feature_names_in_.tolist() == ['temp', 'moisture', 'interaction']:
                    self.feature_names_in_ = self.feature_names_in_[:2]
            self.layers = [(z[f'W_{i}'], z[f'b_{i}'], str(z[f'activation_{i}'].item()))
                           for i in range(int(z['n_layers'].item()))]
            self.negative_slope = float(z['negative_slope'].item()) if 'negative_slope' in z else 0.2
        if self.x_scale.shape != self.x_mean.shape or np.any(self.x_scale == 0) or len(self.feature_names_in_) != self.n_features_in_:
            raise ValueError('Invalid input metadata')
        if not self.layers or (self.architecture == 'cfnn' and len(self.layers) != 4):
            raise ValueError('Unexpected layer count')
        width = self.n_features_in_
        for i, (w, b, activation) in enumerate(self.layers):
            if w.ndim != 2 or w.shape[0] != width or b.shape != (w.shape[1],):
                raise ValueError(f'Invalid dimensions at layer {i}')
            if activation not in ('linear', 'leaky_relu', 'tanh', 'relu', 'sigmoid'):
                raise ValueError(f'Unsupported activation: {activation}')
            width = width + w.shape[1] if self.architecture == 'cfnn' and i < 2 else w.shape[1]
        if width != 1:
            raise ValueError('Expected one output')

    def _dense(self, x, i):
        w, b, activation = self.layers[i]
        x = x @ w + b
        if activation == 'leaky_relu':
            x = np.where(x >= 0, x, x * self.negative_slope)
        elif activation == 'tanh':
            x = np.tanh(x)
        elif activation == 'relu':
            x = np.maximum(x, 0)
        elif activation == 'sigmoid':
            x = np.exp(-np.logaddexp(0, -x))
        return x

    def predict(self, X):
        x = (np.asarray(X, dtype=np.float32) - self.x_mean) / self.x_scale
        if self.architecture == 'cfnn':
            h1 = self._dense(x, 0)
            h2 = self._dense(np.concatenate([x, h1], axis=1), 1)
            h3 = self._dense(np.concatenate([x, h1, h2], axis=1), 2)
            x = self._dense(h3, 3)
        else:
            for i in range(len(self.layers)):
                x = self._dense(x, i)
        return (x * self.y_scale + self.y_mean).ravel()


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# kode -> (nama tampilan, file model)
OILS = {
    "mo": ("Mineral Oil", "model_mo"),
    "neo": ("Natural Ester Oil", "model_neo"),
    "seo": ("Synthetic Ester Oil", "model_seo"),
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
MODEL_FEATURES = {}
MODELS = {}
LOAD_ERRORS = {}
MODEL_FILES = {}

for code, (label, basename) in OILS.items():
    errors = []
    for ext in (".pkl", ".npz"):
        filename = basename + ext
        path = os.path.join(BASE_DIR, filename)
        if not os.path.isfile(path):
            errors.append(f"{filename}: file not found")
            continue
        try:
            features = None
            if ext == ".npz":
                model = NumpyDNNRegressor(path)
            else:
                with open(path, "rb") as f:
                    bundle = ModelUnpickler(f).load()
                model = pick_model(bundle)
                if isinstance(bundle, dict):
                    features = bundle.get("input_features")
            MODELS[code] = model
            if features is not None and len(features):
                MODEL_FEATURES[code] = features
            MODEL_FILES[code] = filename
            print(f"[OK] {label}: {filename}")
            break
        except Exception as e:
            MODELS.pop(code, None)
            MODEL_FEATURES.pop(code, None)
            errors.append(f"{filename}: {e}")
            print(f"[WARNING] {filename}: {e}")
    else:
        LOAD_ERRORS[code] = "; ".join(errors)


def predict_bdv(model, temp, moist):
    feats = {"temp": temp, "moisture": moist, "interaction": temp * moist}

    names = getattr(model, "feature_names_in_", None)
    if names is None:
        for code, loaded in MODELS.items():
            if loaded is model and code in MODEL_FEATURES:
                names = MODEL_FEATURES[code]
                n = getattr(model, "n_features_in_", len(names))
                if n == 2 and list(names) == ["temp", "moisture", "interaction"]:
                    names = names[:2]
                break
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
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>BDV Estimation App</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf1f4;color:#20303d;font:15px system-ui,sans-serif}main{max-width:1280px;margin:auto;padding:24px}h1{margin:0}h2{font-size:17px;margin:0 0 12px}.sub,small{color:#61717e}.layout{display:grid;grid-template-columns:300px 1fr;gap:16px}.panel,.metric{background:white;border:1px solid #d5dee5;border-radius:8px;padding:18px}label{display:block;margin:12px 0 5px;font-weight:500}input,select,button{width:100%;padding:10px;border:1px solid #bccbd5;border-radius:5px;font:inherit}button{background:#205d78;color:white;cursor:pointer;margin-top:14px;border:0}button.secondary{background:#e7edf2;color:#20303d}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:16px}.metric{padding:12px}.value{font-size:24px;font-weight:650;display:block;margin-top:5px}.chart{margin-bottom:16px}.chart svg{width:100%;height:auto;display:block}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px}.legend span{white-space:nowrap}.status{padding:10px;background:#eef3f6;margin:12px 0;border-radius:5px}.condition{display:block;font-weight:700;margin-top:8px}.good{color:#187044}.fair{color:#946000}.poor{color:#a42620}.status.poor{background:#fde8e7}.status.fair{background:#fff3cf}.status.good{background:#e5f5e9}.warning{color:#a42620}.normal{color:#187044}#message{color:#a42620;overflow-wrap:anywhere}@media(max-width:850px){.layout{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}}

.status{--led:#94a3b8;display:flex;align-items:center;gap:20px;padding:22px 24px;margin:0 0 16px;border:2px solid var(--led);border-left-width:8px;border-radius:8px;color:#475569;background:#f1f5f9}
.status.good{--led:#22c55e;color:#14532d;background:#e5f5e9}.status.fair{--led:#eab308;color:#854d0e;background:#fff3cf}.status.poor{--led:#ef4444;color:#991b1b;background:#fde8e7}
.status-led{flex:0 0 28px;width:28px;height:28px;border-radius:50%;background:var(--led);border:2px solid rgba(0,0,0,.12);box-shadow:0 0 12px var(--led),inset 0 3px 5px rgba(255,255,255,.6)}
.status-caption{font-size:12px;font-weight:700;letter-spacing:1.2px;margin-bottom:5px}#statusText{display:block;font-size:clamp(18px,2.5vw,28px);font-weight:900;line-height:1.2;overflow-wrap:anywhere}.status.poor .status-led{animation:alarm-pulse 1.3s ease-in-out infinite}@keyframes alarm-pulse{50%{box-shadow:0 0 24px 7px var(--led);opacity:.65}}@media(prefers-reduced-motion:reduce){.status.poor .status-led{animation:none}}
</style></head><body><main><h1>BDV Estimation App</h1><p class="sub">Transformer oil prediction simulation</p><div class="layout"><aside class="panel"><h2>Simulation input</h2><form id="form"><label for="oil">Oil type</label><select id="oil" name="oil">{% for code,label in oils %}<option value="{{code}}">{{label}}</option>{% endfor %}</select><label for="temperature">Temperature (°C)</label><input id="temperature" name="temperature" type="number" step="any" value="40" required><label for="moisture">Water content (ppm)</label><input id="moisture" name="moisture" type="number" min="0" step="any" value="10" required><label for="actual">Actual BDV (kV, optional)</label><input id="actual" name="actual" type="number" min="0" step="any" value="87.8" ><button id="calculate">Calculate BDV</button></form><p id="message" role="alert"></p><hr><h2>Oil-specific thresholds</h2><label for="mt">Maximum water content (ppm)</label><input id="mt" type="number" min="0" step="any" readonly><label for="bt">Minimum BDV (kV)</label><input id="bt" type="number" min="0" step="any" readonly><small>Limits automatically follow the selected oil type. User-defined simulation criteria.</small><button type="button" id="export">Export Data (.xlsx)</button><button type="button" id="import">Import Data (.xlsx)</button><input type="file" id="excelFile" accept=".xlsx" hidden style="display:none"><button class="secondary" id="reset">Reset history</button></aside><section><div id="status" class="status" role="status" aria-live="polite"><span class="status-led" aria-hidden="true"></span><div><div class="status-caption">TRANSFORMER CONDITION</div><strong id="statusText">NO READINGS YET</strong></div></div><div class="metrics"><div class="metric">Temperature<span class="value" id="vtemp">—</span><small>°C</small></div><div class="metric">Water content<span class="value" id="vmoist">—</span><small>ppm</small><span id="waterStatus" class="condition">—</span></div><div class="metric">BDV prediction<span class="value" id="vbdv">—</span><small>kV</small><span id="bdvStatus" class="condition">—</span></div><div class="metric">Absolute error<span class="value" id="verror">—</span><small>%</small></div></div><div class="panel chart"><h2>BDV &amp; Water Content</h2><div class="legend"><span style="color:#1675c1">● Water Content (ppm)</span><span style="color:#16804a">● BDV (kV)</span><span style="color:#1675c1">┄ Water content max</span><span style="color:#16804a">┄ BDV min</span></div><svg id="monitor" viewBox="0 0 840 330" role="img" aria-label="Monitoring chart"></svg><small>Left Y axis: Water Content (ppm). Right Y axis: BDV (kV). X axis: simulation reading number.</small></div><div class="panel chart"><h2>Prediction error (%)</h2><svg id="errors" viewBox="0 0 840 260" role="img" aria-label="Absolute percentage error chart"></svg><small>Only readings with actual BDV greater than zero have an error value.</small></div></section></div></main>
<script>
const $=id=>document.getElementById(id), histories={mo:[],neo:[],seo:[]}, limits={{ limits | tojson }};
const colors={temp:'#d97706',moist:'#1675c1',bdv:'#16804a',error:'#a42620'};
const ns='http://www.w3.org/2000/svg';
function node(svg,tag,attrs,text){const n=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.appendChild(n);return n;}
function limit(id){const v=$(id).value;return v!==''&&$(id).validity.valid&&Number.isFinite(Number(v))?Number(v):null;}
function showPoint(svg,r,p,color,H){
 svg.querySelector('.point-tooltip')?.remove();
 const g=node(svg,'g',{class:'point-tooltip','pointer-events':'none'});
 const fmt=(v,u)=>Number.isFinite(v)?v.toFixed(2)+' '+u:'—';
 const lines=[`Reading #${r.n}`,`Temperature: ${fmt(r.temp,'°C')}`,`Water content: ${fmt(r.moist,'ppm')}`,`Predicted BDV: ${fmt(r.bdv,'kV')}`,`Actual BDV: ${fmt(r.actual,'kV')}`,`Error: ${fmt(r.error,'%')}`,`Status: ${r.overall||'—'}`];
 const w=230,h=lines.length*18+14,tx=Math.max(4,Math.min(840-w-4,p[0]+12)),ty=Math.max(4,Math.min(H-h-4,p[1]-h-8));
 node(g,'circle',{cx:p[0],cy:p[1],r:6,fill:'none',stroke:color,'stroke-width':2});
 node(g,'rect',{x:tx,y:ty,width:w,height:h,rx:6,fill:'white',stroke:color,'stroke-width':1.5});
 lines.forEach((v,i)=>node(g,'text',{x:tx+10,y:ty+18+i*18,fill:'#20303d','font-size':12,'font-weight':i===0?'bold':'normal'},v));
}
function plot(svg,rows,series,H){svg.replaceChildren();svg.onclick=()=>svg.querySelector('.point-tooltip')?.remove();const L=112,R=758,T=25,B=H-42;const x=i=>rows.length<=1?(L+R)/2:L+i*(R-L)/(rows.length-1);const line=(x1,y1,x2,y2,c,dash)=>node(svg,'line',{x1,y1,x2,y2,stroke:c,...(dash?{'stroke-dasharray':'6 5'}:{})});const txt=(x,y,t,c='#61717e',anchor='middle')=>node(svg,'text',{x,y,fill:c,'font-size':11,'text-anchor':anchor},t);for(let j=0;j<=5;j++){const y=B-j*(B-T)/5;line(L,y,R,y,'#e1e7ec');}line(L,B,R,B,'#aab8c3');series.forEach((s,k)=>{const vals=rows.map(r=>r[s.key]).filter(Number.isFinite);for(const v of [s.threshold])if(Number.isFinite(v))vals.push(v);let lo=Math.min(0,...vals),hi=Math.max(1,...vals);const y=v=>B-(v-lo)/(hi-lo)*(B-T);const ax=series.length===1?L:k===0?L:k===1?R:52;line(ax,T,ax,B,s.color);for(let j=0;j<=5;j++){const v=lo+j*(hi-lo)/5;txt(ax+(k===1?7:-7),y(v)+4,Number(v.toPrecision(3)),s.color,k===1?'start':'end');}txt(ax,T-10,s.unit,s.color);if(Number.isFinite(s.threshold)){line(L,y(s.threshold),R,y(s.threshold),s.color,true);txt(k===0?L+8:R-8,Math.max(T+12,y(s.threshold)-6),k===0?`Water max: ${s.threshold} ${s.unit}`:`BDV min: ${s.threshold} ${s.unit}`,s.color,k===0?'start':'end');}let prev=null;rows.forEach((r,i)=>{const v=r[s.key];if(!Number.isFinite(v)){prev=null;return;}const p=[x(i),y(v)];if(prev)line(...prev,...p,s.color);const dot=node(svg,'circle',{cx:p[0],cy:p[1],r:3,fill:s.color});node(dot,'title',{},`${s.key}: ${v.toFixed(2)} ${s.unit}`);const hit=node(svg,'circle',{cx:p[0],cy:p[1],r:9,fill:'transparent',style:'cursor:pointer',tabindex:0,role:'button','aria-label':`Reading ${r.n}, ${s.key}: ${v.toFixed(2)} ${s.unit}`});const activate=e=>{e.stopPropagation();showPoint(svg,r,p,s.color,H);};hit.addEventListener('click',activate);hit.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(e);}if(e.key==='Escape')svg.querySelector('.point-tooltip')?.remove();});prev=p;});});const stride=Math.max(1,Math.ceil(rows.length/10));rows.forEach((r,i)=>{if(i%stride===0||i===rows.length-1)txt(x(i),B+18,r.n);});txt((L+R)/2,H-5,'Reading number');if(!rows.length||!series.some(s=>rows.some(r=>Number.isFinite(r[s.key]))))txt((L+R)/2,(T+B)/2,'No data available');}
function render(){
 const oil=$('oil').value,rows=histories[oil].slice(-200),r=rows.at(-1),lim=limits[oil];
 $('mt').value=lim.water_max; $('bt').value=lim.bdv_min;
 for(const [id,key] of [['vtemp','temp'],['vmoist','moist'],['vbdv','bdv'],['verror','error']])$(id).textContent=r&&Number.isFinite(r[key])?r[key].toFixed(2):'—';
 for(const [id,key] of [['waterStatus','water_status'],['bdvStatus','bdv_status']]){const v=r?.[key];$(id).textContent=v||'—';$(id).className='condition '+(v||'').toLowerCase();}
 $('statusText').textContent=!r?'NO READINGS YET':r.maintenance?'TRANSFORMER NEED MAINTENANCE':'TRANSFORMER STATUS: '+r.overall;
 $('status').className='status '+(r?.overall||'').toLowerCase();
 plot($('monitor'),rows,[{key:'moist',unit:'ppm',color:colors.moist,threshold:lim.water_max},{key:'bdv',unit:'kV',color:colors.bdv,threshold:lim.bdv_min}],330);
 plot($('errors'),rows,[{key:'error',unit:'%',color:colors.error}],260);
}
function setHistoryBusy(busy){for(const id of ['calculate','export','import','reset'])$(id).disabled=busy;}
$('form').addEventListener('submit',async e=>{e.preventDefault();const data=new FormData(e.target),oil=data.get('oil');setHistoryBusy(true);$('message').textContent='';try{const response=await fetch('/api/predict',{method:'POST',body:data});const r=await response.json();if(!response.ok)throw Error(r.error);const rows=histories[oil];r.n=(rows.at(-1)?.n||0)+1;r.timestamp=new Date().toISOString();rows.push(r);render();}catch(err){$('message').textContent=err.message;}finally{setHistoryBusy(false);}});
$('oil').addEventListener('change',()=>{$('message').textContent='';render();});$('reset').addEventListener('click',()=>{if(confirm('Clear history for selected oil?')){histories[$('oil').value]=[];render();}});render();

$('export').addEventListener('click',async()=>{setHistoryBusy(true);try{const res=await fetch('/api/history/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(histories)});if(!res.ok)throw Error((await res.json()).error);const url=URL.createObjectURL(await res.blob());const a=document.createElement('a');a.href=url;a.download='BDV_History_'+new Date().toISOString().slice(0,10)+'.xlsx';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){$('message').textContent=e.message;}finally{setHistoryBusy(false);}});
$('import').addEventListener('click',()=>$('excelFile').click());
$('excelFile').addEventListener('change',async()=>{const f=$('excelFile').files[0];if(!f)return;try{if(!confirm('Replace all current histories with this Excel file?'))return;const data=new FormData();data.append('file',f);setHistoryBusy(true);const res=await fetch('/api/history/import',{method:'POST',body:data});const result=await res.json();if(!res.ok)throw Error(result.error);for(const k of Object.keys(histories))histories[k]=result[k];$('message').textContent='';render();}catch(e){$('message').textContent=e.message;}finally{$('excelFile').value='';setHistoryBusy(false);}});
</script></body></html>"""

@app.get('/')
def index():
    # return render_template_string(HTML_PAGE, oils=[(c,l) for c,(l,_) in OILS.items()], limits=LIMITS)
    return render_template_string(HTML_PAGE, oils=[(c,l) for c,(l,_) in OILS.items() if c != "seo"], limits=LIMITS)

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


HISTORY_COLUMNS = ('n','timestamp','temp','moist','bdv','actual','error','water_status','bdv_status','overall','maintenance')
HISTORY_HEADERS = ('Reading number','Timestamp (UTC)','Temperature (°C)','Water content (ppm)','Predicted BDV (kV)','Actual BDV (kV)','Error (%)','Water status','BDV status','Transformer status','Maintenance')

def normalize_history(oil, rows):
    if not isinstance(rows, list):
        raise ValueError('Invalid history')
    result = []
    for i, row in enumerate(rows, 1):
        r = {'n': i}
        for key in ('temp','moist','bdv','actual','error'):
            value = row.get(key)
            if value is None and key in ('actual','error'):
                r[key] = None
                continue
            if isinstance(value, bool):
                raise ValueError('Invalid numeric value')
            value = float(value)
            if not math.isfinite(value) or (key in ('moist','actual','error') and value < 0):
                raise ValueError('Invalid numeric value')
            r[key] = value
        stamp = row.get('timestamp')
        if stamp:
            dt = datetime.fromisoformat(str(stamp).replace('Z','+00:00'))
            if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
            r['timestamp'] = dt.astimezone(timezone.utc).isoformat()
        else:
            r['timestamp'] = None
        r.update(assess(oil, r['moist'], r['bdv']))
        result.append(r)
    return result

@app.post('/api/history/export')
def export_history():
    try:
        data = request.get_json()
        wb = Workbook()
        wb.remove(wb.active)
        for oil, (label, _) in OILS.items():
            ws = wb.create_sheet(label)
            ws.append(HISTORY_HEADERS)
            for row in normalize_history(oil, data[oil]):
                ws.append([row[k] for k in HISTORY_COLUMNS])
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(16, min(32, len(str(col[0].value))+3))
        buf = BytesIO()
        wb.save(buf)
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name='BDV_History.xlsx', mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    except Exception as e:
        return jsonify(error=f'Export failed: {e}'), 400

@app.post('/api/history/import')
def import_history():
    wb = None
    try:
        f = request.files['file']
        raw = f.read(4*1024*1024+1)
        if len(raw)>4*1024*1024: raise ValueError('Excel file exceeds 4 MB')
        wb = load_workbook(BytesIO(raw), read_only=True, data_only=True)
        result = {}
        for oil, (label, _) in OILS.items():
            rows = wb[label].iter_rows(values_only=True)
            if tuple(next(rows)) != HISTORY_HEADERS: raise ValueError(f'Invalid columns: {label}')
            result[oil] = normalize_history(oil, [dict(zip(HISTORY_COLUMNS, row)) for row in rows if any(v is not None for v in row)])
        return jsonify(result)
    except Exception as e:
        return jsonify(error=f'Import failed: {e}'), 400
    finally:
        if wb is not None: wb.close()

if __name__ == "__main__":
    for msg in LOAD_ERRORS.values():
        print("WARNING:", msg)
    app.run(host="0.0.0.0", port=5000, debug=False)