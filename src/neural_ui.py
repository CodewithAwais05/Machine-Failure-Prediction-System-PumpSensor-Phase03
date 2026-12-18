"""Animated neural background and neuron-level Phase-03 architecture diagrams."""
from __future__ import annotations
import html
import os
from pathlib import Path
import streamlit as st

_ASSET = Path(__file__).resolve().parent / "assets" / "neural_network.js"

def inject(enabled: bool | None = None) -> None:
    if enabled is None:
        enabled = os.getenv("PUMPSENSOR_NEURAL_UI", "1").strip().lower() not in {"0", "false", "no", "off"}
    if not enabled:
        return
    try:
        script = _ASSET.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return
    st.html(f"""
<div id="pumpsensor-neural-visual-layer" aria-hidden="true"><canvas id="pumpsensor-neural-canvas"></canvas></div>
<style>
#pumpsensor-neural-visual-layer{{position:fixed!important;inset:0!important;width:100vw!important;height:100vh!important;z-index:0!important;pointer-events:none!important;overflow:hidden!important;opacity:.85!important}}
#pumpsensor-neural-canvas{{width:100%!important;height:100%!important;display:block!important}}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{{background-color:transparent!important}}
[data-testid="stMain"]{{position:relative!important;z-index:1!important}}
[data-testid="stSidebar"]{{position:relative!important;z-index:2!important}}
@media(prefers-reduced-motion:reduce){{#pumpsensor-neural-visual-layer{{opacity:.35!important}}}}
</style><script>{script}</script>
""", unsafe_allow_javascript=True)

def _label(x, y, text, color="#dbeafe", size=11, weight=600):
    return f'<text x="{x}" y="{y}" text-anchor="middle" fill="{color}" font-family="Inter,Segoe UI,sans-serif" font-size="{size}" font-weight="{weight}">{html.escape(str(text))}</text>'

def _shell(width, height, title, subtitle, body):
    return f'''<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)} architecture" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block">
<defs><linearGradient id="p03bg" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#10243a"/><stop offset="1" stop-color="#171b3b"/></linearGradient></defs>
<rect x="1" y="1" width="{width-2}" height="{height-2}" rx="18" fill="url(#p03bg)" stroke="#4b83aa" stroke-opacity=".4"/>
<text x="24" y="27" fill="#69d2ff" font-size="10" font-weight="800" letter-spacing="2">{html.escape(title.upper())}</text>
<text x="24" y="52" fill="#a9bed2" font-size="11">{html.escape(subtitle)}</text>{body}</svg>'''

def _dense(input_count, units, hidden_layers, title, subtitle):
    """Render every neuron and every dense connection in the configured MLP."""
    layers = [("INPUT", input_count, "#54c7ec")]
    layers += [(f"HIDDEN {i+1}", units, "#9b8cff") for i in range(hidden_layers)]
    layers += [("OUTPUT", 1, "#55dfa8")]
    width = max(760, 180 * len(layers))
    max_neurons = max(count for _, count, _ in layers)
    height = max(430, max_neurons * 7 + 145)
    xs = [80 + i * (width - 160) / (len(layers) - 1) for i in range(len(layers))]
    points, body = [], []
    top, bottom = 100, height - 105
    spacing = (bottom - top) / max(max_neurons - 1, 1)
    for i, (name, total, color) in enumerate(layers):
        ys = [top + (bottom - top) / 2 + (j - (total - 1) / 2) * spacing
              for j in range(total)]
        current = [(xs[i], y) for y in ys]
        points.append(current)
        body.append(_label(xs[i], 78, name, color, 12, 800))
        for y in ys:
            body.append(
                f'<circle cx="{xs[i]:.2f}" cy="{y:.2f}" r="2.8" '
                f'fill="#10243a" stroke="{color}" stroke-width="1.35"/>'
            )
    edges = []
    for left, right in zip(points, points[1:]):
        for x1, y1 in left:
            for x2, y2 in right:
                edges.append(
                    f'<line x1="{x1:.2f}" y1="{y1:.2f}" '
                    f'x2="{x2:.2f}" y2="{y2:.2f}" '
                    'stroke="#76b9e8" stroke-width=".65" opacity=".25"/>'
                )
    body.insert(0, "".join(edges))
    for i, (name, count, color) in enumerate(layers):
        desc = f"{count} neuron" if count == 1 else f"{count} neurons"
        body.append(_label(xs[i], height - 58, desc, "#b5c8d8", 10, 600))
    body.append(_label(
        width / 2, height - 25,
        "Every dot is a neuron; every connecting line is a trainable weight.",
        "#8da9c2", 10, 500
    ))
    return _shell(width, height, title, subtitle, "".join(body))

def _cnn(input_count, units, sequence_length):
    width,height=940,370
    stages=[
      ("INPUT WINDOW",f"{sequence_length} time steps × {input_count} sensors","#54c7ec"),
      ("CONV1D #1",f"{input_count} → {max(16,units)} channels · kernel 3","#9b8cff"),
      ("CONV1D #2",f"{max(16,units)} feature maps · kernel 3","#9b8cff"),
      ("GLOBAL AVG POOL","Compress time dimension","#e9b96e"),
      ("DENSE OUTPUT","1 logit → sigmoid probability","#55dfa8")]
    xs=[100,285,470,655,840]; body=[]
    for i,((name,detail,color),x) in enumerate(zip(stages,xs)):
        if i: body.append(f'<path d="M{xs[i-1]+55} 180 H{x-58} m-10 -6 l10 6 -10 6" stroke="#76b9e8" stroke-width="2" fill="none"/>')
        if i==0:
            for j in range(5): body.append(f'<rect x="{x-35+j*5}" y="{135-j*3}" width="62" height="90" rx="5" fill="#54c7ec" fill-opacity=".1" stroke="{color}"/>')
        elif i in (1,2):
            body.append(f'<rect x="{x-43}" y="125" width="86" height="110" rx="9" fill="none" stroke="{color}"/>')
            for j in range(7): body.append(f'<rect x="{x-30+j*9}" y="137" width="5" height="86" rx="2" fill="{color}" opacity=".7"/>')
        elif i==3:
            for j in range(5): body.append(f'<circle cx="{x-22+j*11}" cy="180" r="5" fill="{color}"/>')
        else: body.append(f'<circle cx="{x}" cy="180" r="18" fill="#10243a" stroke="{color}" stroke-width="3"/><circle cx="{x}" cy="180" r="6" fill="{color}"/>')
        body += [_label(x,95,name,color,10,800),_label(x,270,detail,"#b5c8d8",9,500)]
    body.append(_label(width/2,330,"Convolution filters learn local patterns across time; channels are learned feature maps.","#8da9c2",10,500))
    return _shell(width,height,"1D Convolutional Neural Network","Actual Phase-03 CNN: two Conv1D blocks → adaptive average pooling → dense binary output.","".join(body))

def _lstm(input_count, units, hidden_layers, sequence_length):
    width,height=940,410; xs=[145,390,635]; body=[]
    for i,x in enumerate(xs):
        body.append(f'<rect x="{x-82}" y="112" width="164" height="185" rx="14" fill="#132d45" stroke="#9b8cff" stroke-width="1.5"/>')
        body.append(_label(x,92,f"TIME STEP t+{i}","#69d2ff",10,800))
        for j,(name,color) in enumerate([("FORGET GATE","#e9b96e"),("INPUT GATE","#54c7ec"),("OUTPUT GATE","#55dfa8")]):
            y=140+j*43
            body.append(f'<rect x="{x-58}" y="{y}" width="116" height="29" rx="7" fill="{color}" fill-opacity=".13" stroke="{color}"/>')
            body.append(_label(x,y+19,name,color,9,800))
        body.append(f'<path d="M{x-57} 277 H{x+57}" stroke="#9b8cff" stroke-width="2"/>')
        body.append(_label(x,292,"CELL STATE cₜ","#d8cfff",9,700))
        if i<2: body.append(f'<path d="M{x+84} 205 H{xs[i+1]-88} m-10 -6 l10 6 -10 6" stroke="#76b9e8" stroke-width="2" fill="none"/>')
    body += [_label(145,345,f"Input: {sequence_length} × {input_count}","#b5c8d8",10,500),_label(390,345,f"Hidden size: {units}","#b5c8d8",10,500),_label(635,345,f"Stacked layers: {hidden_layers}","#b5c8d8",10,500)]
    body.append(f'<path d="M720 205 H795" stroke="#55dfa8" stroke-width="2"/><circle cx="830" cy="205" r="19" fill="#10243a" stroke="#55dfa8" stroke-width="3"/><circle cx="830" cy="205" r="6" fill="#55dfa8"/>')
    body.append(_label(830,250,"DENSE OUTPUT","#55dfa8",9,800))
    body.append(_label(width/2,385,"Cell state carries long-term context; hidden state carries recurrent output.","#8da9c2",10,500))
    return _shell(width,height,"Long Short-Term Memory Network","Recurrent cells with input, forget and output gates plus persistent cell state.","".join(body))

def _knn(input_count):
    body=[f'<rect x="45" y="115" width="150" height="95" rx="12" fill="#132d45" stroke="#54c7ec"/>',_label(120,153,"SENSOR VECTOR","#54c7ec",11,800),_label(120,178,f"{input_count} features")]
    body.append('<path d="M195 162 H275 m-10 -6 l10 6 -10 6" stroke="#76b9e8" stroke-width="2" fill="none"/>')
    for x,y,name,color in [(390,120,"N1","#55dfa8"),(445,105,"N2","#e9b96e"),(500,140,"N3","#55dfa8"),(390,205,"N4","#e9b96e"),(470,220,"N5","#55dfa8")]:
        body += [f'<line x1="275" y1="162" x2="{x}" y2="{y}" stroke="#76b9e8" opacity=".4"/>',f'<circle cx="{x}" cy="{y}" r="17" fill="#10243a" stroke="{color}" stroke-width="2.5"/>',_label(x,y+4,name,color,9,800)]
    body += [_label(445,270,"Nearest reference samples","#b5c8d8",10,500),'<path d="M530 162 H625 m-10 -6 l10 6 -10 6" stroke="#76b9e8" stroke-width="2" fill="none"/>','<rect x="630" y="115" width="175" height="95" rx="12" fill="#132d45" stroke="#55dfa8"/>',_label(717,153,"WEIGHTED VOTE","#55dfa8",11,800),_label(717,178,"Failure probability")]
    return _shell(850,340,"K-Nearest Neighbours","KNN is a classical ML algorithm, not a neural network; this shows distance search and voting.","".join(body))

def architecture_diagram(architecture="ANN", *, input_features=52, hidden_units=64, hidden_layers=2, sequence_length=12):
    """Render the selected model's real layer/cell structure and neuron counts."""
    selected=architecture if architecture in {"ANN","DNN","CNN","LSTM","KNN"} else "ANN"
    features=max(1,int(input_features)); units=max(4,int(hidden_units)); layers=1 if selected=="ANN" else max(1,int(hidden_layers)); seq=max(2,int(sequence_length))
    if selected in {"ANN","DNN"}:
        title="Artificial Neural Network" if selected=="ANN" else "Deep Neural Network"
        subtitle=f"{features} sensor inputs → {layers} hidden layer(s) × {units} neurons → 1 sigmoid output. Dense layers are fully connected."
        svg=_dense(features,units,layers,title,subtitle)
    elif selected=="CNN": svg=_cnn(features,units,seq)
    elif selected=="LSTM": svg=_lstm(features,units,layers,seq)
    else: svg=_knn(features)
    st.markdown(f"""
<div class="ps03-architecture-card">
 <div class="ps03-architecture-header"><div><div class="ps03-architecture-kicker">NEURON-LEVEL ARCHITECTURE · {html.escape(selected)}</div><div class="ps03-architecture-title">{html.escape(selected)} model structure</div></div><span class="ps03-architecture-chip">{html.escape(selected)} SELECTED</span></div>
 {svg}
 <div class="ps03-architecture-legend"><span><i class="ps03-dot ps03-input"></i>Input</span><span><i class="ps03-dot ps03-hidden"></i>Hidden / feature processing</span><span><i class="ps03-dot ps03-output"></i>Output</span><span class="ps03-legend-note">Actual layer sizes are labelled; large dense layers use representative dots for readability.</span></div>
</div>
<style>
.ps03-architecture-card{{margin:.8rem 0 1.35rem;padding:1.1rem 1.15rem;border:1px solid rgba(100,190,255,.25);border-radius:20px;background:linear-gradient(135deg,rgba(13,35,57,.94),rgba(24,24,51,.9));box-shadow:0 18px 48px rgba(0,0,0,.16),inset 0 1px rgba(255,255,255,.05);backdrop-filter:blur(14px)}}
.ps03-architecture-header{{display:flex;align-items:center;justify-content:space-between;gap:1rem;margin-bottom:.6rem}}
.ps03-architecture-kicker{{font:800 .62rem ui-monospace,monospace;letter-spacing:.16em;color:#69d2ff;margin-bottom:.35rem}}
.ps03-architecture-title{{font-size:1.03rem;font-weight:800;color:#f2f8ff}}
.ps03-architecture-chip{{border:1px solid rgba(102,211,255,.38);border-radius:999px;padding:.4rem .68rem;color:#8ce1ff;background:rgba(39,141,190,.12);font:800 .58rem ui-monospace,monospace;white-space:nowrap}}
.ps03-architecture-legend{{display:flex;align-items:center;flex-wrap:wrap;gap:.9rem;margin-top:.65rem;color:#b5c8d8;font-size:.72rem}}
.ps03-architecture-legend span{{display:inline-flex;align-items:center;gap:.35rem}}
.ps03-dot{{display:inline-block;width:9px;height:9px;border-radius:50%}}.ps03-input{{background:#54c7ec}}.ps03-hidden{{background:#9b8cff}}.ps03-output{{background:#55dfa8}}.ps03-legend-note{{color:#819db5;font-size:.65rem}}
@media(max-width:640px){{.ps03-architecture-card{{padding:.8rem}}.ps03-architecture-chip{{font-size:.5rem}}}}
</style>
""", unsafe_allow_html=True)
