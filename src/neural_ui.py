
"""Streamlit-safe animated neural background and Phase-03 architecture."""
from __future__ import annotations

import html
import os
from pathlib import Path
import streamlit as st

_ASSET = Path(__file__).resolve().parent / "assets" / "neural_network.js"


def inject(enabled: bool | None = None) -> None:
    if enabled is None:
        enabled = os.getenv(
            "PUMPSENSOR_NEURAL_UI", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}

    if not enabled:
        return

    try:
        script = _ASSET.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return

    st.html(f"""
<div id="pumpsensor-neural-visual-layer" aria-hidden="true">
    <canvas id="pumpsensor-neural-canvas"></canvas>
</div>

<style>
#pumpsensor-neural-visual-layer {{
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    z-index: 0 !important;
    pointer-events: none !important;
    overflow: hidden !important;
    opacity: .85 !important;
}}

#pumpsensor-neural-canvas {{
    width: 100% !important;
    height: 100% !important;
    display: block !important;
}}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {{
    background-color: transparent !important;
}}

[data-testid="stMain"] {{
    position: relative !important;
    z-index: 1 !important;
}}

[data-testid="stSidebar"] {{
    position: relative !important;
    z-index: 2 !important;
}}

@media (prefers-reduced-motion: reduce) {{
    #pumpsensor-neural-visual-layer {{
        opacity: .35 !important;
    }}
}}
</style>

<script>
{script}
</script>
""", unsafe_allow_javascript=True)


def architecture_diagram(architecture: str = "ANN") -> None:
    """Render a model-specific architecture map for the currently selected model."""
    diagrams = {
        "ANN": ("FEED-FORWARD NEURAL NETWORK", "A compact dense network maps one sensor snapshot to a failure-risk score.",
            [("01 · INPUT", "Sensor vector", "All cleaned sensor features"), ("02 · DENSE", "Fully connected", "One trainable hidden layer"), ("03 · ACTIVATION", "ReLU + dropout", "Non-linear feature learning"), ("04 · OUTPUT", "Sigmoid score", "Healthy / failure probability")],
            "ANN · SINGLE HIDDEN LAYER · PYTORCH"),
        "CNN": ("1D CONVOLUTIONAL NEURAL NETWORK", "Convolutions scan short sensor-history windows to learn local temporal patterns.",
            [("01 · INPUT", "Sensor window", "Time × sensor channels"), ("02 · CONVOLVE", "Conv1D blocks", "Learn local signal patterns"), ("03 · POOL", "Global pooling", "Compress feature maps"), ("04 · OUTPUT", "Dense + sigmoid", "Failure probability")],
            "CNN · TEMPORAL CONVOLUTIONS · PYTORCH"),
        "KNN": ("K-NEAREST NEIGHBOURS", "A classical ML model compares a sensor vector with stored training examples.",
            [("01 · INPUT", "Sensor vector", "Scaled sensor measurements"), ("02 · DISTANCE", "Distance search", "Compare reference rows"), ("03 · NEIGHBOURS", "Nearest K = 7", "Select closest examples"), ("04 · VOTE", "Weighted vote", "Estimate failure probability")],
            "KNN · INSTANCE-BASED LEARNING · SCIKIT-LEARN"),
        "LSTM": ("LONG SHORT-TERM MEMORY NETWORK", "A recurrent network reads ordered sensor windows and carries temporal context through its hidden state.",
            [("01 · INPUT", "Sensor sequence", "Chronological time × features"), ("02 · RECURRENT", "LSTM cells", "Input / forget / output gates"), ("03 · MEMORY", "Hidden state", "Retain temporal context"), ("04 · OUTPUT", "Dense + sigmoid", "Failure probability")],
            "LSTM · SEQUENCE LEARNING · PYTORCH"),
        "DNN": ("DEEP FEED-FORWARD NETWORK", "Multiple dense layers learn progressively richer combinations of sensor features.",
            [("01 · INPUT", "Sensor vector", "Scaled sensor measurements"), ("02 · HIDDEN 01", "Dense + ReLU", "First-level patterns"), ("03 · HIDDEN 02+", "Deep feature stack", "Higher-level patterns"), ("04 · OUTPUT", "Sigmoid score", "Healthy / failure probability")],
            "DNN · MULTI-LAYER PERCEPTRON · PYTORCH"),
    }
    selected = architecture if architecture in diagrams else "ANN"
    kind, summary, stages, note = diagrams[selected]
    pieces = []
    for index, (kicker, title, detail) in enumerate(stages):
        pieces.append(
            f'<div class="ps03-stage"><small>{html.escape(kicker)}</small>'
            f'<b>{html.escape(title)}</b><span>{html.escape(detail)}</span></div>'
        )
        if index < len(stages) - 1:
            pieces.append('<div class="ps03-arrow" aria-hidden="true">›</div>')
    flow = "".join(pieces)
    st.markdown(f"""
<section class="ps03-model-map" aria-label="{html.escape(selected)} model architecture">
  <div class="ps03-map-head"><div>
    <div class="ps03-map-kicker">LIVE ARCHITECTURE VIEW · {html.escape(selected)}</div>
    <h3>{html.escape(kind)}</h3><p>{html.escape(summary)}</p>
  </div><div class="ps03-map-chip">{html.escape(selected)} SELECTED</div></div>
  <div class="ps03-model-flow">{flow}</div>
  <div class="ps03-map-foot"><span class="ps03-live-dot"></span>{html.escape(note)}</div>
</section>
<style>
.ps03-model-map{{margin:.75rem 0 1.25rem;padding:1.15rem 1.2rem;border:1px solid rgba(100,190,255,.24);border-radius:20px;background:linear-gradient(135deg,rgba(13,35,57,.92),rgba(24,24,51,.86));box-shadow:0 18px 48px rgba(0,0,0,.16),inset 0 1px rgba(255,255,255,.05);backdrop-filter:blur(14px)}}
.ps03-map-head{{display:flex;align-items:flex-start;justify-content:space-between;gap:1rem;margin-bottom:1.1rem}}
.ps03-map-kicker{{font:800 .62rem ui-monospace,monospace;letter-spacing:.17em;color:#69d2ff;margin-bottom:.42rem}}
.ps03-map-head h3{{font-size:1.05rem;line-height:1.3;margin:0;color:#f2f8ff}}
.ps03-map-head p{{font-size:.78rem;line-height:1.55;color:#a9bed2;margin:.4rem 0 0;max-width:760px}}
.ps03-map-chip{{flex:0 0 auto;border:1px solid rgba(102,211,255,.38);border-radius:999px;padding:.42rem .7rem;color:#8ce1ff;background:rgba(39,141,190,.12);font:800 .58rem ui-monospace,monospace;letter-spacing:.1em}}
.ps03-model-flow{{display:flex;align-items:stretch;gap:.4rem}}
.ps03-stage{{flex:1;min-width:0;min-height:112px;padding:.82rem .72rem;border:1px solid rgba(102,190,255,.25);border-radius:13px;background:linear-gradient(145deg,rgba(32,91,125,.3),rgba(55,47,105,.24));display:flex;flex-direction:column;justify-content:center;gap:.38rem;transition:transform .2s,border-color .2s,box-shadow .2s}}
.ps03-stage:hover{{transform:translateY(-3px);border-color:rgba(110,220,255,.65);box-shadow:0 8px 24px rgba(30,160,220,.12)}}
.ps03-stage small{{font:800 .58rem ui-monospace,monospace;letter-spacing:.1em;color:#72d8ff}}
.ps03-stage b{{font-size:.83rem;line-height:1.3;color:#f2f8ff}}
.ps03-stage span{{font-size:.68rem;line-height:1.4;color:#a9bed2}}
.ps03-arrow{{align-self:center;flex:0 0 auto;color:#68d4ff;font-size:1.5rem;text-shadow:0 0 14px rgba(72,190,255,.7);animation:ps03Arrow 1.8s ease-in-out infinite}}
.ps03-map-foot{{display:flex;align-items:center;gap:.5rem;margin-top:.9rem;color:#7fabc6;font:700 .58rem ui-monospace,monospace;letter-spacing:.1em}}
.ps03-live-dot{{width:7px;height:7px;border-radius:50%;background:#67e8b5;box-shadow:0 0 12px #67e8b5;animation:ps03Live 1.6s ease-in-out infinite}}
@keyframes ps03Arrow{{50%{{transform:translateX(3px);opacity:.55}}}}
@keyframes ps03Live{{50%{{opacity:.4;transform:scale(.8)}}}}
@media(max-width:760px){{.ps03-map-head{{flex-direction:column}}.ps03-model-flow{{display:grid;grid-template-columns:1fr}}.ps03-stage{{min-height:76px}}.ps03-arrow{{justify-self:center;transform:rotate(90deg)}}}}
@media(prefers-reduced-motion:reduce){{.ps03-model-map *{{animation:none!important;transition:none!important}}}}
</style>
""", unsafe_allow_html=True)
