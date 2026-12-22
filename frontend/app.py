"""Streamlit UI for multimodal medical RAG.   Run:  streamlit run app.py"""
import streamlit as st

import api

st.set_page_config(page_title="MedRAG · similar-case search", page_icon="🧠", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 3rem; max-width: 1400px;}
  .disclaimer {background:#FDF3E4; border:1px solid #F1D2A4; border-radius:10px; padding:.55rem .9rem; font-size:.9rem; color:#5b4210;}
  .eyebrow {color:#0E7C7B; font-weight:700; letter-spacing:.18em; font-size:.75rem;}
  .case-meta {font-size:.85rem; color:#5B6472; line-height:1.35;}
  .pill {display:inline-block; padding:1px 9px; border-radius:999px; font-size:.78rem; font-weight:700; margin-right:4px;}
  .pill.Glioma {background:#FBEAE6; color:#A33A24;} .pill.Meningioma {background:#E6F2F1; color:#0E7C7B;}
  .pill.Pituitary {background:#E9EEF6; color:#2E4A6B;} .pill.No {background:#EEF1F4; color:#5B6472;} .pill.Other {background:#EEF1F4; color:#5B6472;}
  .score {font-family: ui-monospace, Menlo, monospace; font-size:.8rem; color:#14213D;}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🧠 MedRAG")
    st.caption("Multimodal RAG for medical images: similar cases + a cited written comparison.")
    try:
        h = api.health()
        st.success(f"Backend connected · {h['cases']} cases")
        st.caption(f"**Answer model:** {h['llm']['provider']} ({h['llm']['model']})  \n"
                   f"**Image embeddings:** {h.get('image_model', h['image_embeddings'])}  \n"
                   f"**Report embeddings:** {h.get('text_model', h['text_embeddings'])}  \n"
                   f"**Text → image search:** {'yes' if h.get('text_to_image') else 'no'}")
        if h.get("needs_reindex"):
            st.warning("The embedding model changed. Rebuild the index on the Case library page.")
        if h.get("error"):
            st.error(h["error"])
        st.session_state["health"] = h
    except Exception as e:
        st.error(f"Backend not reachable at {api.BACKEND}: {e}")
        st.session_state["health"] = None

pages = [st.Page("views/analyze.py", title="Analyze", icon="🔍", default=True),
         st.Page("views/library.py", title="Case library", icon="🗂️"),
         st.Page("views/history.py", title="History", icon="🕘")]
st.navigation(pages).run()
