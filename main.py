"""
main.py
-------

FastAPI application for the Call Center Sentiment & Quality Dashboard.  This
service lets users upload audio recordings of call‑center interactions, runs
automatic speech recognition (ASR) to transcribe the audio, then sends the
transcript to the OpenAI API to classify sentiment, extract topics and
generate a short conversation quality comment.  Results are stored in memory
for demonstration and summarised on a dashboard with simple charts.

Before using, make sure to install the dependencies listed in `requirements.txt`
and set the `OPENAI_API_KEY` and `OPENAI_MODEL` environment variables.  If
Whisper is not installed or you prefer a different ASR tool, modify
`transcribe_audio()` accordingly.
"""

import os
import json
from datetime import datetime
from typing import Dict, List

from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

# Optional: install these packages in your environment
try:
    import whisper  # type: ignore
except ImportError:
    whisper = None

try:
    import openai  # type: ignore
except ImportError:
    openai = None


app = FastAPI(title="Call Center Sentiment & Quality Dashboard")
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))

# Load configuration from environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
if openai and OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

# Load Whisper model lazily
_whisper_model = None

def load_whisper_model() -> "whisper.Whisper":
    """Load and cache the Whisper ASR model."""
    global _whisper_model
    if _whisper_model is None:
        if whisper is None:
            raise RuntimeError(
                "Whisper library is not installed. Install `whisper` or modify transcribe_audio() to use a different ASR backend."
            )
        # Use a small model by default for faster inference; change as needed
        _whisper_model = whisper.load_model("base")
    return _whisper_model


def transcribe_audio(file_path: str) -> str:
    """Transcribe an audio file to text using Whisper.

    Args:
        file_path: Path to the audio file on disk.

    Returns:
        Transcript as a string.
    """
    model = load_whisper_model()
    try:
        result = model.transcribe(file_path)
    except Exception as exc:
        raise RuntimeError(f"Transcription failed: {exc}")
    return result.get("text", "").strip()


def analyze_transcript(transcript: str) -> Dict[str, str]:
    """Use OpenAI's ChatCompletion API to classify sentiment, extract topics and
    generate a quality comment for a transcript.

    Returns a dictionary with keys `sentiment`, `topics`, and `quality_comment`.
    """
    if openai is None or not OPENAI_API_KEY:
        raise RuntimeError(
            "OpenAI library is not installed or OPENAI_API_KEY is not set. Install `openai` and configure the API key."
        )
    prompt = (
        "You are a call center quality control assistant. Given the following call transcript, "
        "perform the following tasks:\n"
        "1. Classify the overall customer sentiment as Positive, Neutral or Negative.\n"
        "2. Identify up to three key topics discussed in the call.\n"
        "3. Write a short quality comment for the agent highlighting what went well or what could be improved.\n\n"
        f"Transcript:\n{transcript}\n\n"
        "Return the result as a JSON object with keys 'sentiment', 'topics' (a list of strings), "
        "and 'quality_comment'."
    )
    try:
        response = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=400,
        )
        content = response.choices[0].message["content"].strip()
        analysis = json.loads(content)
    except Exception as exc:
        # If parsing fails, return fallback values
        analysis = {
            "sentiment": "Unknown",
            "topics": [],
            "quality_comment": f"Failed to analyze transcript: {exc}"
        }
    return analysis


# In-memory store for call analyses
call_history: List[Dict] = []


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the main dashboard page."""
    # Prepare data for charts: sentiment counts and calls per day
    sentiment_counts = {"Positive": 0, "Neutral": 0, "Negative": 0, "Unknown": 0}
    daily_counts: Dict[str, int] = {}
    for call in call_history:
        sentiment = call.get("sentiment", "Unknown")
        sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        day = call["timestamp"].strftime("%Y-%m-%d")
        daily_counts[day] = daily_counts.get(day, 0) + 1
    # Sort daily counts by date for chart labels
    sorted_days = sorted(daily_counts.keys())
    calls_per_day = [daily_counts[day] for day in sorted_days]
    # Pass everything to template
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "calls": call_history,
            "sentiment_counts": sentiment_counts,
            "days": sorted_days,
            "calls_per_day": calls_per_day,
        },
    )


@app.post("/upload")
async def upload_call(request: Request, file: UploadFile = File(...)):
    """
    Handle audio file uploads: save the file temporarily, transcribe it,
    analyse the transcript with OpenAI and store the results.  After
    processing, redirect back to the home page.
    """
    if not file:
        return RedirectResponse("/", status_code=303)
    # Save uploaded file to a temporary location
    contents = await file.read()
    tmp_dir = os.path.join(os.path.dirname(__file__), "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_path = os.path.join(tmp_dir, file.filename)
    with open(tmp_path, "wb") as f:
        f.write(contents)
    # Transcribe
    try:
        transcript = transcribe_audio(tmp_path)
    except Exception as exc:
        # Clean up file and report error via session
        os.remove(tmp_path)
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error_message": f"Audio transcription failed: {exc}",
                "calls": call_history,
                "sentiment_counts": {},
                "days": [],
                "calls_per_day": [],
            },
            status_code=500,
        )
    # Clean up temp file
    os.remove(tmp_path)
    # Analyse transcript
    try:
        analysis = analyze_transcript(transcript)
    except Exception as exc:
        analysis = {
            "sentiment": "Unknown",
            "topics": [],
            "quality_comment": f"Analysis failed: {exc}"
        }
    # Record the call data
    call_data = {
        "id": len(call_history) + 1,
        "timestamp": datetime.now(),
        "filename": file.filename,
        "transcript": transcript,
        "sentiment": analysis.get("sentiment", "Unknown"),
        "topics": analysis.get("topics", []),
        "quality_comment": analysis.get("quality_comment", ""),
    }
    call_history.append(call_data)
    # Redirect back to home page
    return RedirectResponse("/", status_code=303)