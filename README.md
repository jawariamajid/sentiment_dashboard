# Call Center Sentiment & Quality Dashboard

This repository contains a minimal web application that demonstrates how to transcribe call‑center recordings, classify sentiment and conversational topics, and provide high‑level quality comments (CQC) for agent evaluation.  It exposes a simple dashboard where you can upload audio files, view the generated analysis for each call, and monitor aggregate trends.

## Overview

1. **Upload & Transcription:**  The user uploads a call recording (`.wav`/`.mp3`) via the web form.  The server runs a speech‑to‑text model (e.g. Whisper) to produce a transcript.  You can substitute any ASR library you prefer.
2. **Sentiment & Topic Analysis:**  The transcript is sent to the OpenAI API (configured to use the GPT‑4o‑mini model) with a carefully engineered prompt that instructs the model to label the overall sentiment (Positive/Neutral/Negative), list key conversation topics, and write a short quality summary.
3. **Dashboard:**  The application stores each call analysis in memory (for demonstration purposes) and uses Chart.js to visualise sentiment distribution and call volume over time.  The main page shows a table of recent calls and their analyses.

## Setup

1. **Clone this repository** and change into its directory.
2. **Create a virtual environment** and activate it (optional):

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** The dependencies include the `whisper` library for ASR and `openai` for GPT‑4o‑mini.  If you prefer another speech‑to‑text backend (e.g. `faster-whisper` or `vosk`), adjust the code in `main.py` accordingly.

4. **Set environment variables:**

   ```bash
   export OPENAI_API_KEY="your-openai-api-key"
   export OPENAI_MODEL="gpt-4o-mini"  # or another ChatCompletion model ID
   ```

5. **Run the server:**

   ```bash
   uvicorn main:app --reload
   ```

   Open a browser and navigate to `http://127.0.0.1:8000/` to use the dashboard.

## Usage

On the home page you can upload a call recording and click **Analyze Call**.  After a short processing time, the transcript will be analysed and displayed in the table below.  The “Sentiment” column shows the overall tone of the call (Positive/Neutral/Negative), the “Topics” column lists key subject areas discussed, and the “Quality Comment” provides qualitative feedback on the agent’s performance.

Two charts on the right summarise the data: one shows the count of calls per sentiment class, and the other shows the number of calls received each day.  The charts update automatically when new calls are processed.

## Customisation

* **Replacing Whisper:**  If you cannot or do not wish to use OpenAI’s Whisper for ASR, swap out the `transcribe_audio()` function in `main.py` for another library.  Ensure the function returns a transcript string.
* **Fine‑tuning sentiment analysis:**  The prompt used in `analyze_transcript()` can be adjusted to generate more detailed quality comments or extract additional metrics (e.g. escalation detection, compliance breaches).
* **Persistent storage:**  This example stores analyses in memory.  For production use, connect a database (SQLite/PostgreSQL) and persist call analyses.
