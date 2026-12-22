"""Analyze: upload an image and/or ask a question -> similar cases (images) + a written, cited comparison (text)."""
import io
import json
import os
from pathlib import Path

import streamlit as st
from PIL import Image

import api

SAMPLES = Path(os.getenv("SAMPLES_DIR", Path(__file__).resolve().parents[2] / "sample_data" / "queries"))
EXAMPLES = ["Which reference cases look most similar, and what were they diagnosed with?",
            "Ring-enhancing mass with necrotic centre and surrounding oedema",
            "Extra-axial dural-based lesion with a dural tail",
            "Small enhancing sellar lesion"]
DISCLAIMER = ("Decision support only, not a diagnosis. Results are similar cases from your own reference library; "
              "a qualified radiologist must review the images.")


def pill(diagnosis):
    return f'<span class="pill {diagnosis.split()[0]}">{diagnosis}</span>'


def case_card(c):
    st.image(api.image_bytes(c["image_url"]), use_container_width=True)
    sims = []
    if c.get("image_similarity") is not None:
        sims.append(f"image {c['image_similarity']:.2f}")
    if c.get("text_similarity") is not None:
        sims.append(f"report {c['text_similarity']:.2f}")
    location = f" · {c['location']}" if c.get("location") else ""
    size = f" · {c['size_mm']:.0f} mm" if c.get("size_mm") else ""
    st.markdown(f"**{c['ref']} · {c['case_id']}**<br>{pill(c['diagnosis'])}<span class='case-meta'>{c['sequence']}"
                f"{location}{size}</span><br>"
                f"<span class='score'>{' · '.join(sims) or 'text match'}</span><br>"
                f"<span class='case-meta'>found by: {', '.join(c['matched_by'])}</span>", unsafe_allow_html=True)
    with st.expander("Report"):
        st.text(c["report"])


st.markdown('<div class="eyebrow">ANALYZE</div>', unsafe_allow_html=True)
st.title("Find similar cases and compare")
st.markdown(f'<div class="disclaimer">⚠️ {DISCLAIMER}</div>', unsafe_allow_html=True)
st.write("")

left, right = st.columns([1, 1.3], gap="large")
with left:
    up = st.file_uploader("Query image (PNG, JPG or DICOM)", type=["png", "jpg", "jpeg", "dcm"])
    sample_files = sorted(SAMPLES.glob("*.png")) if SAMPLES.exists() else []
    sample = None
    if sample_files:
        meta = {}
        if (SAMPLES / "cases.json").exists():
            meta = {r["image"]: r for r in json.loads((SAMPLES / "cases.json").read_text())}
        names = ["—"] + [p.name for p in sample_files]
        pick = st.selectbox("…or try a sample query image (synthetic)", names,
                            format_func=lambda n: n if n == "—" else f"{n}  ({meta.get(n, {}).get('sequence', '')})")
        if pick != "—":
            sample = SAMPLES / pick
    img_name, img_bytes = (up.name, up.getvalue()) if up else ((sample.name, sample.read_bytes()) if sample else (None, None))
    if img_bytes and not img_name.lower().endswith(".dcm"):
        st.image(img_bytes, caption="Query image", width=260)
with right:
    ex = st.pills("Example questions", EXAMPLES, selection_mode="single")
    question = st.text_area("Question (optional with an image)", value=ex or "", height=90,
                            placeholder="e.g. Which cases look similar and what do their reports say?")
    c1, c2, c3 = st.columns(3)
    k = c1.slider("Similar cases", 3, 10, 5)
    opts = api.options() if st.session_state.get("health") else {"sequences": []}
    seq = c2.selectbox("Sequence filter", ["Any"] + opts["sequences"])
    excl = c3.text_input("Exclude case id", help="Use when the query is itself a library case, to avoid finding itself")
    go = st.button("Analyze", type="primary", use_container_width=True, disabled=not (img_bytes or question.strip()))

if go:
    st.session_state["result"] = None
    st.divider()
    q_col, a_col = st.columns([1, 2.2], gap="large")
    cases_box = st.container()
    state = {"cases": [], "query": None, "errors": [], "answer": ""}

    def tokens():
        for ev in api.analyze_stream(img_name, img_bytes, question, k, None if seq == "Any" else seq, excl or None):
            t = ev["type"]
            if t == "query":
                state["query"] = ev
                with q_col:
                    st.markdown("**Query**")
                    if ev.get("query_image_url"):
                        st.image(api.image_bytes(ev["query_image_url"]), use_container_width=True)
                    if question:
                        st.caption(f"“{question}”")
                    if ev.get("caption"):
                        st.caption(f"Auto-description: {ev['caption']}")
            elif t == "cases":
                state["cases"] = ev["cases"]
                with cases_box:
                    st.markdown(f"#### Similar cases ({len(ev['cases'])})")
                    cols = st.columns(min(5, max(1, len(ev["cases"]))))
                    for i, c in enumerate(ev["cases"]):
                        with cols[i % len(cols)]:
                            case_card(c)
            elif t == "token":
                state["answer"] += ev["text"]
                yield ev["text"]
            elif t in ("error", "warning"):
                state["errors"].append(ev)

    with a_col:
        st.markdown("**Answer**")
        try:
            st.write_stream(tokens())
        except api.ApiError as e:
            st.error(str(e))
        for e in state["errors"]:
            (st.error if e["type"] == "error" else st.warning)(e["message"])
    st.session_state["result"] = {**state, "question": question}

res = st.session_state.get("result")
if res and not go:                                         # re-render last result after widget interactions
    st.divider()
    q_col, a_col = st.columns([1, 2.2], gap="large")
    with q_col:
        st.markdown("**Query**")
        if res["query"] and res["query"].get("query_image_url"):
            st.image(api.image_bytes(res["query"]["query_image_url"]), use_container_width=True)
        if res.get("question"):
            st.caption(f"“{res['question']}”")
    with a_col:
        st.markdown("**Answer**")
        st.markdown(res["answer"])
    st.markdown(f"#### Similar cases ({len(res['cases'])})")
    cols = st.columns(min(5, max(1, len(res["cases"]))))
    for i, c in enumerate(res["cases"]):
        with cols[i % len(cols)]:
            case_card(c)

if res and res["cases"] and res["query"] and res["query"].get("query_image_url"):
    st.divider()
    st.markdown("#### Compare side by side")
    refs = {f"{c['ref']} · {c['case_id']} · {c['diagnosis']}": c for c in res["cases"]}
    choice = st.selectbox("Reference case", list(refs))
    c = refs[choice]
    qa = Image.open(io.BytesIO(api.image_bytes(res["query"]["query_image_url"]))).convert("L")
    ca = Image.open(io.BytesIO(api.image_bytes(c["image_url"]))).convert("L").resize(qa.size)
    m1, m2, m3 = st.columns(3)
    m1.image(qa, caption="Query", use_container_width=True)
    m2.image(ca, caption=f"{c['ref']} · {c['case_id']} ({c['diagnosis']})", use_container_width=True)
    alpha = m3.slider("Overlay: query ↔ reference", 0.0, 1.0, 0.5)
    m3.image(Image.blend(qa, ca, alpha), caption="Overlay", use_container_width=True)
