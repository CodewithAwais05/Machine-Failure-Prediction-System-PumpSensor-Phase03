"""Phase-03 overview and entry screen for the PumpSensor Streamlit app."""
from __future__ import annotations

import streamlit as st

from src import hero3d, neural_ui, theme


def _enter_workspace() -> None:
    st.session_state["phase03_entered"] = True


def render(current_theme: str) -> None:
    """Render a theme-aware introduction before opening the full dashboard."""
    palette = theme.PALETTES[current_theme]
    theme.inject(current_theme)
    neural_ui.inject()
    hero3d.render(palette=palette, page="phase03", height=470)

    st.markdown(
        """
        <style>
        .ps03-intro { text-align:center; max-width:940px; margin:.1rem auto 1.3rem; }
        .ps03-kicker { color:var(--pf-accent); font:800 .72rem ui-monospace,monospace;
            letter-spacing:.19em; text-transform:uppercase; }
        .ps03-heading { font:700 clamp(1.55rem,3vw,2.35rem) 'Sora','Manrope',sans-serif;
            letter-spacing:-.045em; margin:.45rem 0; }
        .ps03-copy { color:var(--pf-muted); font-size:1rem; line-height:1.7; }
        .ps03-meta { display:flex; flex-wrap:wrap; justify-content:center; gap:8px; margin:.9rem 0 1.2rem; }
        .ps03-pill { border:1px solid var(--pf-border); border-radius:999px; padding:6px 11px;
            color:var(--pf-muted); font-size:.76rem; background:color-mix(in srgb,var(--pf-card) 75%,transparent); }
        .ps03-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr));
            gap:14px; margin:1.1rem 0 1.4rem; }
        .ps03-card { min-height:154px; padding:19px; border:1px solid var(--pf-border);
            border-radius:17px; background:linear-gradient(145deg,
            color-mix(in srgb,var(--pf-card) 94%,transparent),
            color-mix(in srgb,var(--pf-bg) 88%,transparent)); box-shadow:var(--pf-shadow); }
        .ps03-num { color:var(--pf-accent); font:700 .72rem ui-monospace,monospace; letter-spacing:.13em; }
        .ps03-card h3 { font-size:1rem; margin:.55rem 0 .35rem; }
        .ps03-card p { color:var(--pf-muted); font-size:.84rem; line-height:1.55; margin:0; }
        @media(max-width:720px) { .ps03-grid { grid-template-columns:1fr; } }
        @media(prefers-reduced-motion:no-preference) {
          .ps03-card { animation:ps03Rise .65s cubic-bezier(.16,1,.3,1) both; }
          .ps03-card:nth-child(2){animation-delay:.08s}.ps03-card:nth-child(3){animation-delay:.16s}
          @keyframes ps03Rise { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:none} }
        }
        </style>
        <section class="ps03-intro">
          <div class="ps03-kicker">PUMPSENSOR · PHASE 03 · DEEP LEARNING</div>
          <div class="ps03-heading">Learn machine behaviour. Model the signals behind failure.</div>
          <div class="ps03-copy">A CPU-first PyTorch workspace for industrial sensor time series,
          neural-model training, chronological evaluation and versioned predictions.</div>
          <div class="ps03-meta">
            <span class="ps03-pill">PYTORCH</span>
            <span class="ps03-pill">ANN · DNN · LSTM</span>
            <span class="ps03-pill">CHRONOLOGICAL VALIDATION</span>
            <span class="ps03-pill">VERSIONED MODEL ARTIFACTS</span>
          </div>
        </section>
        <section class="ps03-grid">
          <article class="ps03-card"><div class="ps03-num">01 / PREPARE</div>
            <h3>Build sensor sequences</h3><p>Use the Phase-02 processed training data, train-only preprocessing and chronological partitions.</p></article>
          <article class="ps03-card"><div class="ps03-num">02 / TRAIN</div>
            <h3>Train neural architectures</h3><p>Configure ANN, DNN or LSTM models with epochs, batch size, learning rate, dropout and early stopping.</p></article>
          <article class="ps03-card"><div class="ps03-num">03 / EVALUATE</div>
            <h3>Compare and predict</h3><p>Review held-out metrics, ROC and precision-recall curves, training history and sensor-history predictions.</p></article>
        </section>
        """,
        unsafe_allow_html=True,
    )

    neural_ui.architecture_diagram()

    left, center, right = st.columns([1, 2, 1])
    with center:
        st.button(
            "ENTER PHASE-03 WORKSPACE  →",
            type="primary",
            use_container_width=True,
            on_click=_enter_workspace,
            key="phase03_enter_workspace",
        )
        st.caption(
            "Open the training dashboard to configure neural models and inspect saved results."
        )

    st.divider()
    c1, c2 = st.columns([2, 1])
    with c1:
        st.caption("PUMPSENSOR / PREDICTIVE MAINTENANCE / PHASE 03")
    with c2:
        selected = st.selectbox(
            "Visual theme",
            theme.THEME_ORDER,
            index=theme.THEME_ORDER.index(current_theme),
            format_func=theme.LABELS.get,
            key="theme_name",
            label_visibility="collapsed",
        )
        if selected != current_theme:
            st.rerun()
