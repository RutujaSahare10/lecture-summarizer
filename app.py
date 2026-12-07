"""Lecture / Meeting Summarizer (100% free, runs locally)
Audio -> faster-whisper (transcript) -> Ollama LLM (summary, notes, action items, flashcards)."""

import csv
import io
import os
import tempfile
from typing import List, Optional

import streamlit as st
from pydantic import BaseModel, Field

AUDIO_TYPES = ["mp3", "wav", "m4a", "aac", "ogg", "flac", "mp4", "webm"]
CHUNK_WORDS = 2500  # transcript is split into chunks this big for the LLM


# ---------- Schemas (Ollama is forced to return JSON matching these) ----------
class ActionItem(BaseModel):
    task: str
    owner: Optional[str] = Field(None, description="Person responsible, only if mentioned")
    deadline: Optional[str] = Field(None, description="Deadline, only if mentioned")


class Flashcard(BaseModel):
    question: str
    answer: str


class ChunkOutput(BaseModel):
    notes: List[str]
    action_items: List[ActionItem]
    flashcards: List[Flashcard]


class Overview(BaseModel):
    title: str
    summary: str


class Result(BaseModel):
    title: str
    summary: str
    notes: List[str]
    action_items: List[ActionItem]
    flashcards: List[Flashcard]
    transcript: str


# ---------- Step 1: speech to text ----------
@st.cache_resource(show_spinner=False)
def load_whisper(size: str):
    from faster_whisper import WhisperModel

    # int8 keeps memory low and works on CPU; uses GPU automatically if available
    return WhisperModel(size, device="auto", compute_type="int8")


def transcribe(data: bytes, suffix: str, size: str, progress) -> str:
    model = load_whisper(size)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        segments, info = model.transcribe(path, vad_filter=True)
        parts = []
        for seg in segments:  # generator: transcription happens as we loop
            parts.append(seg.text.strip())
            if info.duration:
                progress.progress(min(seg.end / info.duration, 1.0))
        return " ".join(parts)
    finally:
        os.remove(path)


# ---------- Step 2: LLM via Ollama ----------
def ask(model: str, prompt: str, schema):
    import ollama

    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format=schema.model_json_schema(),
        options={"temperature": 0.2, "num_ctx": 8192},
    )
    return schema.model_validate_json(resp.message.content)


def chunk_text(text: str, size: int = CHUNK_WORDS) -> List[str]:
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)] or [""]


def summarize(transcript: str, model: str, status) -> Result:
    chunks = chunk_text(transcript)
    notes, actions, cards = [], [], []

    for i, chunk in enumerate(chunks, 1):
        status.write(f"Writing notes... part {i}/{len(chunks)}")
        out = ask(
            model,
            "You are an expert note-taker. From this part of a lecture or meeting transcript produce:\n"
            "- notes: 5-10 concise bullet points of the key ideas\n"
            "- action_items: concrete tasks (owner/deadline only if stated; empty list if none)\n"
            "- flashcards: 4-6 question/answer pairs testing the important ideas\n"
            "Use only what is in the transcript. Do not invent details.\n\n"
            f"TRANSCRIPT:\n{chunk}",
            ChunkOutput,
        )
        notes += out.notes
        actions += out.action_items
        cards += out.flashcards

    status.write("Writing title and summary...")
    joined = "\n".join(f"- {n}" for n in notes)
    overview = ask(
        model,
        "Based on these notes from a lecture or meeting, write a short title and a "
        "3-5 sentence summary.\n\nNOTES:\n" + joined[:12000],
        Overview,
    )

    return Result(
        title=overview.title,
        summary=overview.summary,
        notes=notes,
        action_items=actions,
        flashcards=cards[:15],
        transcript=transcript,
    )


# ---------- Exports ----------
def to_markdown(r: Result) -> str:
    out = [f"# {r.title}", "", "## Summary", r.summary, "", "## Notes"]
    out += [f"- {n}" for n in r.notes]
    out += ["", "## Action items"]
    out += [
        f"- [ ] {a.task}"
        + (f" (owner: {a.owner})" if a.owner else "")
        + (f" (due: {a.deadline})" if a.deadline else "")
        for a in r.action_items
    ] or ["- None"]
    out += ["", "## Flashcards"]
    out += [f"**Q:** {c.question}\n**A:** {c.answer}\n" for c in r.flashcards]
    out += ["", "## Transcript", r.transcript]
    return "\n".join(out)


def flashcards_tsv(r: Result) -> str:
    """Tab-separated front/back, importable into Anki."""
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t")
    for c in r.flashcards:
        w.writerow([c.question, c.answer])
    return buf.getvalue()


# ---------- UI ----------
st.set_page_config(page_title="Lecture Summarizer", page_icon="🎧", layout="wide")
st.title("🎧 Lecture & Meeting Summarizer")
st.caption("Runs 100% on your laptop. No API keys, no cost, audio never leaves your machine.")

with st.sidebar:
    st.header("Settings")
    whisper_size = st.selectbox(
        "Speech model (Whisper)",
        ["tiny", "base", "small", "medium"],
        index=2,
        help="Bigger = more accurate but slower. 'small' is a good balance.",
    )
    llm = st.text_input(
        "Ollama model",
        os.getenv("OLLAMA_MODEL", "llama3.2"),
        help="Must be pulled first, e.g. `ollama pull llama3.2`. Try qwen2.5:7b for better quality if you have 16 GB RAM.",
    )

file = st.file_uploader("Audio file", type=AUDIO_TYPES)
if file:
    st.audio(file)

if st.button("Summarize", type="primary", disabled=not file):
    try:
        with st.status("Working...", expanded=True) as status:
            status.write(f"Transcribing with Whisper ({whisper_size})... first run downloads the model")
            bar = st.progress(0.0)
            transcript = transcribe(
                file.getvalue(), os.path.splitext(file.name)[1] or ".mp3", whisper_size, bar
            )
            if not transcript.strip():
                raise RuntimeError("No speech detected in this audio.")
            st.session_state["result"] = summarize(transcript, llm, status)
            status.update(label="Done", state="complete")
    except Exception as e:
        msg = str(e)
        if "connect" in msg.lower() or "refused" in msg.lower():
            msg = "Can't reach Ollama. Install it from https://ollama.com and make sure it is running."
        elif "not found" in msg.lower():
            msg = f"Ollama model '{llm}' isn't installed. Run: ollama pull {llm}"
        st.error(msg)

r: Optional[Result] = st.session_state.get("result")
if r:
    st.header(r.title)
    t_sum, t_act, t_cards, t_tr = st.tabs(["Summary & notes", "Action items", "Flashcards", "Transcript"])

    with t_sum:
        st.subheader("Summary")
        st.write(r.summary)
        st.subheader("Key notes")
        for n in r.notes:
            st.markdown(f"- {n}")

    with t_act:
        if r.action_items:
            st.table([{"Task": a.task, "Owner": a.owner or "-", "Deadline": a.deadline or "-"} for a in r.action_items])
        else:
            st.info("No action items found.")

    with t_cards:
        for i, c in enumerate(r.flashcards, 1):
            with st.expander(f"{i}. {c.question}"):
                st.write(c.answer)
        st.download_button("Download for Anki (.tsv)", flashcards_tsv(r), "flashcards.tsv")

    with t_tr:
        st.write(r.transcript)

    st.divider()
    st.download_button("Download everything (.md)", to_markdown(r), "notes.md")
