# 🎧 Lecture & Meeting Summarizer (100% free, runs locally)

Upload a lecture or meeting recording and get:

- **Summary** and **key notes**
- **Action items** (task, owner, deadline)
- **Flashcards** (exportable to Anki)
- A full **transcript**
- One-click Markdown download

Everything runs on your own laptop: no API keys, no cost, and your audio never leaves your machine.

**Stack:** Python, Streamlit, [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (speech-to-text), [Ollama](https://ollama.com) (local LLM).

## Setup

1. **Install Ollama** from https://ollama.com, then pull a model:
   ```bash
   ollama pull llama3.2        # ~2 GB, works on most laptops
   # better quality if you have 16 GB RAM:
   # ollama pull qwen2.5:7b
   ```
2. **Install the app:**
   ```bash
   git clone https://github.com/<your-username>/lecture-summarizer.git
   cd lecture-summarizer
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Run it:**
   ```bash
   streamlit run app.py
   ```
   The first run downloads the Whisper model automatically (one time).

## Put it on GitHub

```bash
git init
git add .
git commit -m "Lecture summarizer"
git branch -M main
git remote add origin https://github.com/<your-username>/lecture-summarizer.git
git push -u origin main
```

## How it works

1. **Whisper** transcribes the audio on your CPU/GPU.
2. The transcript is split into chunks so long recordings fit the model's context window.
3. **Ollama** (forced to return JSON matching a Pydantic schema) extracts notes, action items and flashcards from each chunk, then writes a title and summary from the combined notes.
4. Streamlit shows the result in tabs and offers downloads.

## Tips

- Slow on your laptop? Pick the `base` Whisper model in the sidebar.
- Want better accuracy? Pick `medium` (needs more RAM) and a larger Ollama model.
- Summaries are only as good as the local model, so skim them before trusting action items.

## Ideas to extend

- Save past sessions to SQLite
- Quiz mode for flashcards
- PDF export
- Speaker labels (diarization)
