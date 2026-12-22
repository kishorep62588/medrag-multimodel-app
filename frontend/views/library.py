"""Case library: browse, add and remove reference cases; rebuild the index after changing models."""
from collections import Counter

import streamlit as st

import api

st.markdown('<div class="eyebrow">CASE LIBRARY</div>', unsafe_allow_html=True)
st.title("Reference cases the search compares against")
st.caption("Each case is a de-identified image + its report + labels. Only add images you are allowed to use; "
           "DICOM tags (names, IDs, dates) are never stored, only the pixels.")

h = st.session_state.get("health")
if h and h.get("needs_reindex"):
    st.warning("The embedding model in .env changed since the index was built. Rebuild it so search works.")

opts = api.options() if h else {"diagnoses": [], "sequences": []}

with st.expander("➕ Add a case", expanded=False):
    with st.form("add", clear_on_submit=True):
        f = st.file_uploader("Image (PNG, JPG or DICOM)", type=["png", "jpg", "jpeg", "dcm"])
        a, b, c = st.columns(3)
        case_id = a.text_input("Case id *", placeholder="e.g. HOSP-2026-0142 (no patient names)")
        diagnosis = b.selectbox("Diagnosis *", opts["diagnoses"])
        sequence = c.selectbox("Sequence", opts["sequences"])
        a, b, c, d = st.columns(4)
        modality = a.text_input("Modality", "MRI")
        age = b.number_input("Age", 0, 120, value=None)
        sex = c.selectbox("Sex", ["", "F", "M"])
        size = d.number_input("Lesion size (mm)", 0.0, 300.0, value=None)
        location = st.text_input("Location", placeholder="e.g. left frontal")
        report = st.text_area("Report", height=120, placeholder="FINDINGS: …\nIMPRESSION: …")
        synthetic = st.checkbox("Synthetic / test case")
        if st.form_submit_button("Add and index", type="primary"):
            if not (f and case_id.strip()):
                st.error("Image and case id are required.")
            else:
                try:
                    r = api.add_case(f.name, f.getvalue(), {"case_id": case_id, "diagnosis": diagnosis, "sequence": sequence,
                                                             "modality": modality, "age": age, "sex": sex, "size_mm": size,
                                                             "location": location, "report": report, "synthetic": synthetic})
                    st.success(f"Added {r['case_id']} and indexed it.")
                except api.ApiError as e:
                    st.error(str(e))

top = st.columns([1, 1, 2])
fd = top[0].selectbox("Diagnosis", ["All"] + opts["diagnoses"])
fs = top[1].selectbox("Sequence", ["All"] + opts["sequences"])
with top[2]:
    st.write("")
    if st.button("Rebuild index", help="Re-embed every case with the models set in .env"):
        with st.spinner("Re-embedding all cases…"):
            try:
                r = api.reindex()
                st.success(f"Re-indexed {r['reindexed']} cases with {r['image_model']} and {r['text_model']}.")
            except api.ApiError as e:
                st.error(str(e))

try:
    rows = api.cases(None if fd == "All" else fd, None if fs == "All" else fs)
except Exception as e:
    st.error(str(e))
    rows = []

counts = Counter(r["diagnosis"] for r in rows)
mcols = st.columns(max(1, len(counts) + 1))
mcols[0].metric("Cases shown", len(rows))
for col, (dx, n) in zip(mcols[1:], sorted(counts.items())):
    col.metric(dx, n)

per_row = 6
for i in range(0, len(rows), per_row):
    cols = st.columns(per_row)
    for col, r in zip(cols, rows[i:i + per_row]):
        with col:
            st.image(api.image_bytes(r["image_url"]), use_container_width=True)
            st.markdown(f"**{r['case_id']}**<br><span class='pill {r['diagnosis'].split()[0]}'>{r['diagnosis']}</span>"
                        f"<span class='case-meta'>{r['sequence']}</span>", unsafe_allow_html=True)
            with st.popover("Details"):
                st.write({k: r[k] for k in ("age", "sex", "location", "size_mm", "modality", "synthetic")})
                st.text(r["report"])
                if st.button("Delete case", key=f"del{r['id']}"):
                    api.delete_case(r["id"])
                    st.rerun()
