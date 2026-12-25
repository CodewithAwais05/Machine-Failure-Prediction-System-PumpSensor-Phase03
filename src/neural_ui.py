"""Readable 2D and interactive 3D architecture diagrams for PumpSensor Phase-03.

This module is presentation-only. It does not construct, inspect, or modify
PyTorch models; all dimensions are supplied by the existing training UI.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
import streamlit as st

_ASSET = Path(__file__).resolve().parent / "assets" / "neural_network.js"

def inject(enabled: bool | None = None) -> None:
    """Keep the existing ambient neural background unchanged."""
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


def _label(x, y, text, color="#dbeafe", size=11, weight=600, anchor="middle"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
        f'font-family="Inter,Segoe UI,sans-serif" font-size="{size}" '
        f'font-weight="{weight}">{html.escape(str(text))}</text>'
    )


def _shell(width, height, title, subtitle, body):
    return f"""<svg viewBox="0 0 {width} {height}" role="img"
      aria-label="{html.escape(title)} architecture" xmlns="http://www.w3.org/2000/svg"
      style="width:100%;height:auto;display:block">
      <defs>
        <linearGradient id="ps03bg" x1="0" y1="0" x2="1" y2="1">
          <stop stop-color="#10243a"/><stop offset="1" stop-color="#171b3b"/>
        </linearGradient>
        <filter id="ps03glow"><feGaussianBlur stdDeviation="3" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>
      <rect x="1" y="1" width="{width-2}" height="{height-2}" rx="18"
        fill="url(#ps03bg)" stroke="#4b83aa" stroke-opacity=".4"/>
      <text x="24" y="27" fill="#69d2ff" font-size="10" font-weight="800"
        letter-spacing="2">{html.escape(title.upper())}</text>
      <text x="24" y="52" fill="#a9bed2" font-size="11">{html.escape(subtitle)}</text>
      {body}</svg>"""



def _svg_viewer_html(svg: str) -> str:
    """Fullscreen-capable, pannable and zoomable 2D architecture viewer."""
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0d1729;color:#dbeafe;font-family:Inter,Segoe UI,sans-serif}}
.viewer{{height:540px;border:1px solid #315477;border-radius:16px;overflow:hidden;background:linear-gradient(140deg,#10243a,#171b3b);display:flex;flex-direction:column}}
.toolbar{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:10px 12px;border-bottom:1px solid #29445f}}
button{{background:#172e49;color:#cfe8ff;border:1px solid #456783;border-radius:8px;padding:7px 11px;font-size:12px;cursor:pointer}}
button:hover{{border-color:#83dfff}}.hint{{margin-left:auto;color:#8da9c2;font-size:11px}}
.viewport{{flex:1;min-height:0;overflow:hidden;display:flex;align-items:center;justify-content:center;cursor:grab;touch-action:none}}
.viewport.dragging{{cursor:grabbing}}svg{{width:100%;height:100%;object-fit:contain;transform-origin:center center;user-select:none}}
.viewer:fullscreen{{height:100vh;width:100vw;border:0;border-radius:0;background:#0d1729}}
.viewer:fullscreen .viewport{{padding:2vh 2vw}}
@media(max-width:650px){{.viewer{{height:430px}}.hint{{width:100%;margin-left:0}}}}
</style></head><body>
<div class="viewer" id="viewer">
<div class="toolbar">
<button id="full">⛶ Full screen</button><button id="minus">− Zoom</button><button id="plus">＋ Zoom</button><button id="reset">Reset view</button>
<span class="hint">Drag to pan · Scroll to zoom · Full-screen for detailed inspection</span>
</div>
<div class="viewport" id="viewport"><div id="drawing" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center">{svg}</div></div>
</div>
<script>
const viewer=document.getElementById('viewer'),vp=document.getElementById('viewport'),drawing=document.getElementById('drawing');
let scale=1,x=0,y=0,drag=false,sx=0,sy=0;
function paint(){{drawing.style.transform='translate('+x+'px,'+y+'px) scale('+scale+')';drawing.style.transformOrigin='center center'}}
function zoom(f){{scale=Math.max(.55,Math.min(3.5,scale*f));paint()}}
document.getElementById('plus').onclick=()=>zoom(1.2);
document.getElementById('minus').onclick=()=>zoom(1/1.2);
document.getElementById('reset').onclick=()=>{{scale=1;x=0;y=0;paint()}};
document.getElementById('full').onclick=async()=>{{try{{if(!document.fullscreenElement)await viewer.requestFullscreen();else await document.exitFullscreen()}}catch(e){{console.warn('Fullscreen unavailable',e)}}}};
document.addEventListener('fullscreenchange',()=>{{document.getElementById('full').textContent=document.fullscreenElement?'⤢ Exit full screen':'⛶ Full screen'}});
vp.addEventListener('pointerdown',e=>{{drag=true;sx=e.clientX-x;sy=e.clientY-y;vp.classList.add('dragging');vp.setPointerCapture(e.pointerId)}});
vp.addEventListener('pointermove',e=>{{if(!drag)return;x=e.clientX-sx;y=e.clientY-sy;paint()}});
vp.addEventListener('pointerup',()=>{{drag=false;vp.classList.remove('dragging')}});
vp.addEventListener('pointercancel',()=>{{drag=false;vp.classList.remove('dragging')}});
vp.addEventListener('wheel',e=>{{e.preventDefault();zoom(e.deltaY<0?1.08:1/1.08)}},{{passive:false}});
</script></body></html>"""


def _dense_svg(input_features, units, hidden_layers, title, subtitle):
    """Draw a sparse, labeled representative view while reporting true sizes."""
    names = [str(name) for name in input_features]
    shown_inputs = names[:10]
    short_inputs = [name if len(name) <= 25 else name[:22].rstrip() + "…" for name in shown_inputs]
    shown_units = min(max(int(units), 4), 8)
    layer_count = max(1, int(hidden_layers))
    layers = [("INPUT", len(names), "#54c7ec")]
    layers += [(f"HIDDEN {i+1}", int(units), "#a895ff") for i in range(layer_count)]
    layers += [("OUTPUT", 1, "#55dfa8")]

    width = max(1000, 260 * (len(layers) - 1) + 220)
    height = 540
    left, right = 240, width - 110
    xs = [left + i * (right - left) / (len(layers) - 1) for i in range(len(layers))]
    top, bottom = 145, 430

    # Keep labels readable: show up to ten real input features and eight
    # representative neurons per hidden layer. True counts remain explicit.
    input_ys = [top + i * (bottom - top) / max(len(shown_inputs) - 1, 1)
                for i in range(len(shown_inputs))]
    hidden_ys = [top + i * (bottom - top) / max(shown_units - 1, 1)
                 for i in range(shown_units)]
    points = [[(xs[0], y) for y in input_ys]]
    for _ in range(layer_count):
        points.append([(xs[len(points)], y) for y in hidden_ys])
    points.append([(xs[-1], (top + bottom) / 2)])

    body = []
    # Restrained, readable connections: each displayed neuron connects to
    # only a few neighbours, rather than drawing thousands of overlapping edges.
    for layer_index, (left_nodes, right_nodes) in enumerate(zip(points, points[1:])):
        for i, (x1, y1) in enumerate(left_nodes):
            targets = sorted({(i + offset) % len(right_nodes)
                              for offset in (0, 1, 2)})
            for j in targets:
                x2, y2 = right_nodes[j]
                body.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="#79bde8" stroke-width="1.15" opacity=".32"/>'
                )

    for layer_index, (name, count, color) in enumerate(layers):
        x = xs[layer_index]
        body.append(_label(x, 91, name, color, 12, 800))
        body.append(_label(x, 111, f"{count:,} actual", "#a9bed2", 10, 600))
        if layer_index == 0:
            for i, (feature, short_feature, y) in enumerate(zip(shown_inputs, short_inputs, input_ys)):
                body.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="#10243a" '
                    f'stroke="{color}" stroke-width="2"/>'
                )
                body.append(
                    f'<text x="{x-18}" y="{y+4}" text-anchor="end" fill="#d8e8f6" '
                    f'font-family="Inter,Segoe UI,sans-serif" font-size="10" font-weight="600">'
                    f'<title>{html.escape(feature)}</title>{html.escape(short_feature)}</text>'
                )
            if len(names) > len(shown_inputs):
                body.append(_label(x - 18, bottom + 29,
                                   f"+ {len(names)-len(shown_inputs)} more features",
                                   "#8da9c2", 9, 500, "end"))
        elif layer_index == len(layers) - 1:
            body.append(
                f'<circle cx="{x:.1f}" cy="{(top+bottom)/2:.1f}" r="12" '
                f'fill="#55dfa8" stroke="#b5ffe0" stroke-width="2" filter="url(#ps03glow)"/>'
            )
            body.append(_label(x + 23, (top+bottom)/2 + 4,
                               "Failure Probability", "#d8e8f6", 11, 700, "start"))
        else:
            for neuron_index, (_, y) in enumerate(points[layer_index]):
                body.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="#171b3b" '
                    f'stroke="{color}" stroke-width="2"/>'
                )
                body.append(_label(x + 14, y + 3,
                                   f"H{layer_index}-N{neuron_index+1:02d}",
                                   "#e1dcff", 8, 600, "start"))

    body.append(_label(width/2, 500,
        "Representative neurons and connections shown for readability · actual layer sizes labelled",
        "#8da9c2", 10, 500))
    return _shell(width, height, title, subtitle, "".join(body))


def _lstm(input_count, units, hidden_layers, sequence_length):
    width, height = 940, 410
    xs = [145, 390, 635]
    body = []
    for i, x in enumerate(xs):
        body.append(
            f'<rect x="{x-82}" y="112" width="164" height="185" rx="14" '
            'fill="#132d45" stroke="#9b8cff" stroke-width="1.5"/>'
        )
        body.append(_label(x, 92, f"TIME STEP t+{i}", "#69d2ff", 10, 800))
        for j, (name, color) in enumerate([
            ("FORGET GATE", "#e9b96e"), ("INPUT GATE", "#54c7ec"),
            ("OUTPUT GATE", "#55dfa8")
        ]):
            y = 140 + j * 43
            body.append(
                f'<rect x="{x-58}" y="{y}" width="116" height="29" rx="7" '
                f'fill="{color}" fill-opacity=".13" stroke="{color}"/>'
            )
            body.append(_label(x, y+19, name, color, 9, 800))
        body.append(f'<path d="M{x-57} 277 H{x+57}" stroke="#9b8cff" stroke-width="2"/>')
        body.append(_label(x, 292, "CELL STATE cₜ", "#d8cfff", 9, 700))
        if i < 2:
            body.append(
                f'<path d="M{x+84} 205 H{xs[i+1]-88} m-10 -6 l10 6 -10 6" '
                'stroke="#76b9e8" stroke-width="2" fill="none"/>'
            )
    body += [
        _label(145, 345, f"Input: {sequence_length} × {input_count}", "#b5c8d8", 10, 500),
        _label(390, 345, f"Hidden size: {units}", "#b5c8d8", 10, 500),
        _label(635, 345, f"Stacked layers: {hidden_layers}", "#b5c8d8", 10, 500),
    ]
    body.append(
        '<path d="M720 205 H795" stroke="#55dfa8" stroke-width="2"/>'
        '<circle cx="830" cy="205" r="19" fill="#10243a" stroke="#55dfa8" stroke-width="3"/>'
        '<circle cx="830" cy="205" r="6" fill="#55dfa8"/>'
    )
    body.append(_label(830, 250, "DENSE OUTPUT", "#55dfa8", 9, 800))
    body.append(_label(width/2, 385,
        "Cell state carries long-term context; hidden state carries recurrent output.",
        "#8da9c2", 10, 500))
    return _shell(width, height, "Long Short-Term Memory Network",
                  "Recurrent cells with input, forget and output gates plus persistent cell state.",
                  "".join(body))


def _knn(input_count):
    body = [
        '<rect x="45" y="115" width="150" height="95" rx="12" fill="#132d45" stroke="#54c7ec"/>',
        _label(120, 153, "SENSOR VECTOR", "#54c7ec", 11, 800),
        _label(120, 178, f"{input_count} features"),
        '<path d="M195 162 H275 m-10 -6 l10 6 -10 6" stroke="#76b9e8" stroke-width="2" fill="none"/>',
    ]
    for x, y, name, color in [
        (390, 120, "N1", "#55dfa8"), (445, 105, "N2", "#e9b96e"),
        (500, 140, "N3", "#55dfa8"), (390, 205, "N4", "#e9b96e"),
        (470, 220, "N5", "#55dfa8")
    ]:
        body += [
            f'<line x1="275" y1="162" x2="{x}" y2="{y}" stroke="#76b9e8" opacity=".4"/>',
            f'<circle cx="{x}" cy="{y}" r="17" fill="#10243a" stroke="{color}" stroke-width="2.5"/>',
            _label(x, y+4, name, color, 9, 800),
        ]
    body += [
        _label(445, 270, "Nearest reference samples", "#b5c8d8", 10, 500),
        '<path d="M530 162 H625 m-10 -6 l10 6 -10 6" stroke="#76b9e8" stroke-width="2" fill="none"/>',
        '<rect x="630" y="115" width="175" height="95" rx="12" fill="#132d45" stroke="#55dfa8"/>',
        _label(717, 153, "WEIGHTED VOTE", "#55dfa8", 11, 800),
        _label(717, 178, "Failure probability"),
    ]
    return _shell(850, 340, "K-Nearest Neighbours",
                  "KNN is a classical ML algorithm, not a neural network; this shows distance search and voting.",
                  "".join(body))


def _three_d_html(payload):
    """Self-contained iframe UI; Three.js is used only for client-side rendering."""
    template = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;background:#0d1729;color:#dbeafe;font-family:Inter,Segoe UI,sans-serif}
.panel{border:1px solid #315477;border-radius:16px;overflow:hidden;background:linear-gradient(140deg,#10243a,#171b3b)}
.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:12px 14px;border-bottom:1px solid #29445f}
button{background:#172e49;color:#cfe8ff;border:1px solid #456783;border-radius:8px;padding:7px 11px;font-size:12px;cursor:pointer}
button.active{background:#12658a;border-color:#65d4ff;color:white}button:hover{border-color:#83dfff}
.note{margin-left:auto;color:#8da9c2;font-size:11px}#stage{height:520px;position:relative;touch-action:pan-y}
.panel:fullscreen{width:100vw;height:100vh;border:0;border-radius:0;display:flex;flex-direction:column;background:#0d1729}
.panel:fullscreen #stage{height:auto;flex:1;min-height:0}
canvas{display:block;width:100%;height:100%}.legend{padding:9px 14px;color:#8da9c2;font-size:11px;border-top:1px solid #29445f}
#fallback{display:none;padding:35px;text-align:center;color:#f4c27b}
</style></head><body><div class="panel">
<div class="toolbar">
<button id="auto" class="active">Auto rotate: On</button><button id="labels" class="active">Labels: On</button>
<button id="links" class="active">Connections: On</button><button id="reset">Reset view</button><button id="fullscreen">⛶ Full screen</button>
<span id="selection" class="note">Left-drag: rotate · Right-drag: pan · Scroll: zoom · Click a neuron to inspect</span></div>
<div id="stage"><div id="fallback">3D view could not load. Check that the browser can access the Three.js CDN.</div></div>
<div class="legend">Cyan: input features · Violet: hidden neurons · Green: output · Representative nodes are shown; true layer sizes are labelled.</div>
</div>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"}}</script>
<script type="module">
const cfg=__PAYLOAD__;
const stage=document.getElementById('stage');
const fallback=document.getElementById('fallback');
try{
 const THREE=await import('three');
 const {OrbitControls}=await import('https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js');
 const scene=new THREE.Scene();scene.background=new THREE.Color(0x0d1729);
 const camera=new THREE.PerspectiveCamera(42,stage.clientWidth/stage.clientHeight,.1,1000);
 camera.position.set(0,3.5,19);
 const renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});
 renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(stage.clientWidth,stage.clientHeight);
 renderer.outputColorSpace=THREE.SRGBColorSpace;stage.appendChild(renderer.domElement);
 const controls=new OrbitControls(camera,renderer.domElement);
 controls.enableDamping=true;controls.dampingFactor=.06;controls.autoRotate=true;controls.autoRotateSpeed=.55;
 controls.enableRotate=true;controls.enablePan=true;controls.screenSpacePanning=true;
 controls.minPolarAngle=.02;controls.maxPolarAngle=Math.PI-.02;
 controls.minAzimuthAngle=-Infinity;controls.maxAzimuthAngle=Infinity;
 controls.minDistance=7;controls.maxDistance=48;controls.rotateSpeed=.9;controls.panSpeed=.85;controls.zoomSpeed=1.1;
 controls.mouseButtons={LEFT:THREE.MOUSE.ROTATE,MIDDLE:THREE.MOUSE.DOLLY,RIGHT:THREE.MOUSE.PAN};
 controls.touches={ONE:THREE.TOUCH.ROTATE,TWO:THREE.TOUCH.DOLLY_PAN};
 controls.target.set(0,0,0);
 scene.add(new THREE.AmbientLight(0xffffff,1.5));
 const key=new THREE.PointLight(0x74cfff,38,40);key.position.set(2,5,8);scene.add(key);
 const architecture=cfg.architecture||'ANN';
 const layers=architecture==='KNN'
 ? [{name:'INPUT FEATURES',count:cfg.features.length,labels:cfg.features.slice(0,8),color:0x54c7ec},
    {name:'NEAREST SAMPLES',count:cfg.reference_count||5,labels:Array.from({length:8},(_,i)=>'Sample '+(i+1)),color:0xe9b96e},
    {name:'WEIGHTED VOTE',count:1,labels:['Failure Probability'],color:0x55dfa8}]
 : architecture==='LSTM'
 ? [{name:'INPUT SEQUENCE',count:cfg.sequence_length+' × '+cfg.features.length,labels:cfg.features.slice(0,8).map((x)=>'t: '+x),color:0x54c7ec},
    ...Array.from({length:cfg.hidden_layers},(_,i)=>({name:'LSTM CELL LAYER '+(i+1),count:cfg.hidden_units,labels:['Forget gate','Input gate','Output gate','Cell state','Hidden state','Candidate state'],color:0xa895ff})),
    {name:'DENSE OUTPUT',count:1,labels:['Failure Probability'],color:0x55dfa8}]
 : [{name:'INPUT',count:cfg.features.length,labels:cfg.features.slice(0,10),color:0x54c7ec},
    ...Array.from({length:cfg.hidden_layers},(_,i)=>({name:'HIDDEN '+(i+1),count:cfg.hidden_units,labels:Array.from({length:8},(_,j)=>'H'+(i+1)+'-N'+String(j+1).padStart(2,'0')),color:0xa895ff})),
    {name:'OUTPUT',count:1,labels:['Failure Probability'],color:0x55dfa8}];
 camera.position.set(0,3.5,Math.max(19,(layers.length-1)*3.15));controls.update();
 const maxNodes=Math.max(...layers.map(l=>l.labels.length));
 const positions=[],groups=[],lineObjects=[],particles=[],nodeObjects=[];
 const makeText=(text,color)=>{
  const c=document.createElement('canvas');const ctx=c.getContext('2d');c.width=512;c.height=96;
  ctx.font='bold 30px Inter,Segoe UI,sans-serif';ctx.fillStyle='#'+color.toString(16).padStart(6,'0');ctx.textAlign='center';ctx.fillText(text,256,58,500);
  const tex=new THREE.CanvasTexture(c);tex.colorSpace=THREE.SRGBColorSpace;
  const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:tex,transparent:true,depthWrite:false,depthTest:false}));
  sprite.scale.set(2.1,.4,1);return sprite;
 };
 layers.forEach((layer,li)=>{
  const x=(li-(layers.length-1)/2)*3.5;const layerPts=[];
  const ys=layer.labels.map((_,i)=>((layer.labels.length-1)/2-i)*Math.min(1.05,7.2/Math.max(1,layer.labels.length-1)));
  layer.labels.forEach((label,i)=>{
   const p=new THREE.Vector3(x,ys[i],(i%3-1)*.18);layerPts.push(p);
   const mat=new THREE.MeshStandardMaterial({color:layer.color,emissive:layer.color,emissiveIntensity:.26,roughness:.32,metalness:.12});
   const mesh=new THREE.Mesh(new THREE.SphereGeometry(li === layers.length - 1 ? 0.19 : 0.115,24,18),mat);mesh.position.copy(p);mesh.userData={layerIndex:li,nodeIndex:i,label};scene.add(mesh);nodeObjects.push({mesh,layerIndex:li,nodeIndex:i,label,baseColor:layer.color});
   const glow=new THREE.Mesh(new THREE.SphereGeometry(li === layers.length - 1 ? 0.25 : 0.16,18,14),new THREE.MeshBasicMaterial({color:layer.color,transparent:true,opacity:.08,depthWrite:false}));glow.position.copy(p);scene.add(glow);
   if(li===0||li===layers.length-1){const sprite=makeText(label,layer.color);sprite.position.set(x-(li===0?1.15:-1.45),ys[i],.25);scene.add(sprite);groups.push(sprite);}
   else {const sprite=makeText(label,layer.color);sprite.position.set(x+.82,ys[i],.2);scene.add(sprite);groups.push(sprite);}
  });
  positions.push(layerPts);
  const heading=makeText(layer.name+' · '+layer.count+' actual',layer.color);heading.position.set(x,4.6,0);heading.scale.set(3.2,.5,1);scene.add(heading);groups.push(heading);
 });
 // Sparse, deterministic edges between representative neurons.
 for(let li=0;li<positions.length-1;li++){
  const a=positions[li],b=positions[li+1];
  a.forEach((p,i)=>{
   [i% b.length,(i+1)%b.length,(i+3)%b.length].forEach(j=>{
    const q=b[j];const geo=new THREE.BufferGeometry().setFromPoints([p,q]);
    const line=new THREE.Line(geo,new THREE.LineBasicMaterial({color:0x79bde8,transparent:true,opacity:.32}));scene.add(line);lineObjects.push({line,sourceLayer:li,sourceIndex:i,targetLayer:li+1,targetIndex:j});
    if(li<2 && (i+j)%3===0){const dot=new THREE.Mesh(new THREE.SphereGeometry(.045,10,8),new THREE.MeshBasicMaterial({color:0x9be8ff}));scene.add(dot);particles.push({dot,p,q,phase:Math.random()});}
   });
  });
 }
 let auto=true,showLabels=true,showLinks=true;
 const selection=document.getElementById('selection');
 const resetHighlight=()=>lineObjects.forEach(({line})=>{line.material.color.setHex(0x79bde8);line.material.opacity=.32;});
 const selectNode=node=>{
  if(!node){resetHighlight();selection.textContent='Left-drag: rotate · Right-drag: pan · Scroll: zoom · Click a neuron to inspect';return;}
  lineObjects.forEach(edge=>{
   const connected=(edge.sourceLayer===node.layerIndex&&edge.sourceIndex===node.nodeIndex)||(edge.targetLayer===node.layerIndex&&edge.targetIndex===node.nodeIndex);
   edge.line.material.color.setHex(connected?0x55dfa8:0x79bde8);edge.line.material.opacity=connected?1:.045;
  });
  selection.textContent=node.label+' · layer '+(node.layerIndex+1)+' · connected paths highlighted';
 };
 document.getElementById('auto').onclick=e=>{auto=!auto;controls.autoRotate=auto;e.target.textContent='Auto rotate: '+(auto?'On':'Off');e.target.classList.toggle('active',auto)};
 document.getElementById('labels').onclick=e=>{showLabels=!showLabels;groups.forEach(g=>g.visible=showLabels);e.target.textContent='Labels: '+(showLabels?'On':'Off');e.target.classList.toggle('active',showLabels)};
 document.getElementById('links').onclick=e=>{showLinks=!showLinks;lineObjects.forEach(g=>g.line.visible=showLinks);particles.forEach(g=>g.dot.visible=showLinks);e.target.textContent='Connections: '+(showLinks?'On':'Off');e.target.classList.toggle('active',showLinks)};
 document.getElementById('reset').onclick=()=>{camera.position.set(0,3.5,Math.max(19,(layers.length-1)*3.15));controls.target.set(0,0,0);controls.update();selectNode(null)};
 const raycaster=new THREE.Raycaster(),pointer=new THREE.Vector2();let pointerStart=null;
 renderer.domElement.addEventListener('pointerdown',e=>{pointerStart={x:e.clientX,y:e.clientY}});
 renderer.domElement.addEventListener('pointerup',e=>{
  if(!pointerStart||Math.hypot(e.clientX-pointerStart.x,e.clientY-pointerStart.y)>5){pointerStart=null;return;}
  pointerStart=null;const rect=renderer.domElement.getBoundingClientRect();
  pointer.x=((e.clientX-rect.left)/rect.width)*2-1;pointer.y=-((e.clientY-rect.top)/rect.height)*2+1;
  raycaster.setFromCamera(pointer,camera);const hit=raycaster.intersectObjects(nodeObjects.map(n=>n.mesh),false)[0];
  if(hit){selectNode(nodeObjects.find(n=>n.mesh===hit.object))}else{selectNode(null)}
 });
  document.getElementById('fullscreen').onclick=async()=>{try{if(!document.fullscreenElement)await document.querySelector('.panel').requestFullscreen();else await document.exitFullscreen()}catch(err){console.warn('Fullscreen unavailable',err)}};
  document.addEventListener('fullscreenchange',()=>{document.getElementById('fullscreen').textContent=document.fullscreenElement?'⤢ Exit full screen':'⛶ Full screen'});
 const clock=new THREE.Clock();let frame=0;
 function animate(){frame=requestAnimationFrame(animate);const t=clock.getElapsedTime();controls.update();particles.forEach(o=>{const u=(t*.22+o.phase)%1;o.dot.position.lerpVectors(o.p,o.q,u)});renderer.render(scene,camera)}
 animate();
 const resize=new ResizeObserver(()=>{const w=stage.clientWidth,h=stage.clientHeight;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h)});resize.observe(stage);
}catch(err){fallback.style.display='block';console.error('PumpSensor 3D architecture:',err)}
</script></body></html>"""
    return template.replace("__PAYLOAD__", json.dumps(payload).replace("</", "<\\/"))


def architecture_diagram(
    architecture="ANN", *, input_features=52, hidden_units=64,
    hidden_layers=2, sequence_length=12, feature_names=None
):
    """Render the chosen architecture; visual settings never affect training."""
    selected = architecture if architecture in {"ANN", "DNN", "LSTM", "KNN"} else "ANN"
    features = list(feature_names or [f"Feature {i+1}" for i in range(int(input_features))])
    features = [str(name) for name in features]
    units = max(4, int(hidden_units))
    layers = max(1, int(hidden_layers))
    seq = max(2, int(sequence_length))

    st.markdown(
        f"""<div class="ps03-architecture-card">
        <div class="ps03-architecture-kicker">NEURON-LEVEL ARCHITECTURE · {html.escape(selected)}</div>
        <div class="ps03-architecture-title">{html.escape(selected)} model structure</div>
        <div class="ps03-architecture-caption">Explore a clean labeled 2D diagram or rotate the interactive 3D architecture. Displayed neurons are representative; actual layer sizes are preserved in the labels.</div>
        </div>
        <style>
        .ps03-architecture-card{{margin:.8rem 0 .5rem;padding:1rem 1.15rem;border:1px solid rgba(100,190,255,.25);border-radius:16px;background:linear-gradient(135deg,rgba(13,35,57,.94),rgba(24,24,51,.9));}}
        .ps03-architecture-kicker{{font:800 .62rem ui-monospace,monospace;letter-spacing:.16em;color:#69d2ff;margin-bottom:.35rem}}
        .ps03-architecture-title{{font-size:1.03rem;font-weight:800;color:#f2f8ff}}
        .ps03-architecture-caption{{font-size:.8rem;color:#a9bed2;margin-top:.35rem}}
        </style>""",
        unsafe_allow_html=True,
    )

    if selected in {"ANN", "DNN"}:
        title = "Artificial Neural Network" if selected == "ANN" else "Deep Neural Network"
        subtitle = (
            f"{len(features)} named sensor inputs → {layers} hidden layer(s) × "
            f"{units} neurons → 1 sigmoid output. Dense layers are fully connected."
        )
        svg = _dense_svg(features, units, layers, title, subtitle)
    elif selected == "LSTM":
        svg = _lstm(len(features), units, layers, seq)
    else:
        svg = _knn(len(features))

    view_2d, view_3d = st.tabs(["2D · Architecture diagram", "3D · Interactive architecture"])
    with view_2d:
        st.components.v1.html(_svg_viewer_html(svg), height=590, scrolling=False)
    with view_3d:
        st.components.v1.html(
            _three_d_html({
                "architecture": selected,
                "features": features,
                "hidden_units": units,
                "hidden_layers": layers,
                "sequence_length": seq,
                "reference_count": 5,
            }),
            height=590,
            scrolling=False,
        )
    st.caption(
        "Input labels use the same human-readable sensor names as Manual Prediction. "
        "The diagram is a representative view only; the PyTorch model and its parameters are unchanged."
    )
