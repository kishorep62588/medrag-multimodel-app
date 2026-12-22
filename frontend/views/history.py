"""History: past analyses, so answers can be reviewed and audited."""
import streamlit as st

import api

st.markdown('<div class="eyebrow">HISTORY</div>', unsafe_allow_html=True)
st.title("Past analyses")
try:
    items = api.history(30)
except Exception as e:
    st.error(str(e))
    items = []
if not items:
    st.info("No analyses yet.")
for a in items:
    with st.container(border=True):
        c1, c2 = st.columns([1, 4])
        if a.get("query_image_url"):
            c1.image(api.image_bytes(a["query_image_url"]), use_container_width=True)
        c2.markdown(f"**{a['created_at'][:19].replace('T', ' ')} UTC** · model: {a['llm']}")
        if a.get("question"):
            c2.markdown(f"“{a['question']}”")
        c2.caption("Similar cases: " + ", ".join(f"{r['case_id']} ({r['diagnosis']})" for r in a["results"]))
        with c2.expander("Answer"):
            st.markdown(a["answer"])
