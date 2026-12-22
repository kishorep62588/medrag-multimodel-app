"""Generation: turn the query + retrieved cases into a written comparison, streamed token by token.

The answer is TEXT; the IMAGES in the response are the retrieved library cases (and the query image),
returned alongside the text so the clinician can look at them. Nothing is diagnosed automatically.
"""
import base64
from collections import defaultdict
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from .config import settings
from .embeddings import MissingKeyError

DISCLAIMER = ("Decision support only - not a diagnosis. Similar cases are retrieved from your reference library; "
              "a qualified radiologist must review the images.")

SYSTEM_PROMPT = """You are a clinical decision-support assistant for qualified clinicians reviewing medical images (e.g. brain MRI).
You receive: an optional QUERY image, an optional clinician question, and the most similar REFERENCE CASES retrieved
from the institution's library, each with its image, labels and report, numbered [C1], [C2], ...

Rules:
- Use only what you can see in the images and what the reference reports say. Cite cases like [C2].
- Compare the query with the reference cases: location, size, margins, enhancement, oedema, mass effect, signal.
- Say which diagnoses the similar cases carry and how consistent they are, but DO NOT give a definitive diagnosis.
- Point out differences, low similarity, poor image quality or conflicting cases. Never invent measurements.
- If cases are marked SYNTHETIC, say the comparison is a demonstration only.
- Format: **Summary** (2-3 sentences), **Most similar cases** (bullets with [Cn]), **Differences and caveats**,
  **Suggested next steps for the clinician** (e.g. other sequences, prior studies, MDT review).
- End with exactly: "{disclaimer}"
""".format(disclaimer=DISCLAIMER)

DESCRIBE_PROMPT = ("Describe this medical image objectively for a similarity search, in 2-4 sentences: modality and "
                   "sequence if visible, anatomical location of any abnormality, approximate size relative to the organ, "
                   "margins, signal/enhancement pattern, surrounding oedema, mass effect. Do not name a diagnosis.")


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def get_chat_model():
    p = settings.llm_provider
    if p == "gemini":
        if not settings.google_api_key:
            raise MissingKeyError("Set GOOGLE_API_KEY in backend/.env, or set LLM_PROVIDER=extractive / ollama.")
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=settings.gemini_chat_model, google_api_key=settings.google_api_key, temperature=0.1)
    if p == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0.1)
    return None                                                     # extractive: no LLM


def llm_name():
    return {"gemini": settings.gemini_chat_model, "ollama": settings.ollama_model}.get(settings.llm_provider, "extractive")


def describe_image(llm, path: Path) -> str | None:
    """Approach A at query time: a vision LLM writes a findings-style description used to search reports."""
    if llm is None or not settings.describe_query_image:
        return None
    msg = HumanMessage(content=[{"type": "text", "text": DESCRIBE_PROMPT},
                                {"type": "image_url", "image_url": {"url": data_uri(path)}}])
    return (llm.invoke([msg]).text or "").strip() or None


def case_block(c: dict) -> str:
    sim = []
    if c.get("image_similarity") is not None:
        sim.append(f"image similarity {c['image_similarity']:.2f}")
    if c.get("text_similarity") is not None:
        sim.append(f"report similarity {c['text_similarity']:.2f}")
    head = (f"[{c['ref']}] case {c['case_id']} · diagnosis: {c['diagnosis']} · {c['modality']} {c['sequence']} · "
            f"{c.get('age') or '?'}{c.get('sex') or ''} · location: {c.get('location') or 'n/a'} · "
            f"size: {c.get('size_mm') or 'n/a'} mm · {', '.join(sim) or 'matched by text'}"
            f"{' · SYNTHETIC' if c.get('synthetic') else ''}")
    return f"{head}\nReport: {c['report']}"


def build_messages(question, query_image, caption, cases, with_images=True):
    content = []
    q = question or "Compare the query image with the reference cases and summarise what the similar cases show."
    content.append({"type": "text", "text": f"Clinician question: {q}"})
    if query_image is not None and with_images:
        content += [{"type": "text", "text": "QUERY image:"}, {"type": "image_url", "image_url": {"url": data_uri(query_image)}}]
    if caption:
        content.append({"type": "text", "text": f"Automatic description of the query image: {caption}"})
    content.append({"type": "text", "text": "REFERENCE CASES:\n\n" + "\n\n".join(case_block(c) for c in cases)})
    if with_images:
        for c in cases[: settings.max_llm_images]:
            content += [{"type": "text", "text": f"Image of [{c['ref']}]:"},
                        {"type": "image_url", "image_url": {"url": data_uri(settings.data_dir / c['image_url'].removeprefix('/files/'))}}]
    return [SystemMessage(SYSTEM_PROMPT), HumanMessage(content=content)]


def label_votes(cases):
    """Share of each diagnosis among the retrieved cases, weighted by fused rank score. Descriptive, not a prediction."""
    w = defaultdict(float)
    for c in cases:
        w[c["diagnosis"]] += c["rrf"]
    total = sum(w.values()) or 1
    return sorted(((d, v / total) for d, v in w.items()), key=lambda x: -x[1])


def extractive_answer(question, cases, caption=None):
    """Used when LLM_PROVIDER=extractive (or no key): a structured retrieval summary, no generated prose."""
    if not cases:
        yield "No similar cases were found in the library for this query.\n\n" + f"_{DISCLAIMER}_"
        return
    yield "**Retrieval summary** (no language model configured, so this lists what was retrieved)\n\n"
    if caption:
        yield f"Query description: {caption}\n\n"
    votes = label_votes(cases)
    yield "**Diagnoses among the similar cases** (weighted by rank): " + ", ".join(f"{d} {p:.0%}" for d, p in votes) + "\n\n"
    yield "**Most similar cases**\n\n"
    for c in cases:
        sims = []
        if c.get("image_similarity") is not None:
            sims.append(f"image {c['image_similarity']:.2f}")
        if c.get("text_similarity") is not None:
            sims.append(f"report {c['text_similarity']:.2f}")
        impression = c["report"].split("IMPRESSION:")[-1].strip() if "IMPRESSION:" in c["report"] else c["report"][:160]
        size = f", {c['size_mm']:.0f} mm" if c.get("size_mm") else ""
        yield (f"- **[{c['ref']}] {c['case_id']}** · {c['diagnosis']} · {c['sequence']} · "
             f"{c.get('location') or 'no focal lesion'}{size} "
               f"({', '.join(sims) or 'text match'}). {impression}\n")
    if votes and votes[0][1] < 0.6:
        yield "\nThe similar cases carry different diagnoses: the image pattern is not distinctive in this library.\n"
    if any(c.get("synthetic") for c in cases):
        yield "\nThese reference cases are SYNTHETIC phantoms: demonstration only.\n"
    yield f"\n_{DISCLAIMER}_"
