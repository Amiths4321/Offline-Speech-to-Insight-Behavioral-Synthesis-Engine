import io
import json
import urllib.request
import urllib.error
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse

# NOTE: Run 'pip install openai-whisper torch' to enable local transcription
import whisper

app = FastAPI(title="Offline Speech-to-Insight & Behavioral Synthesis Engine")

OLLAMA_API_URL = "http://10.22.39.192:11434/api/chat"
MODEL_NAME = "qwen2.5vl:latest"

# Local transcription model placeholder
whisper_model = None

# Structured schema for processing conversational dialogue
INSIGHT_SCHEMA = """
{
    "session_summary": "A high-level synthesis of the conversation core topics.",
    "dominant_themes": ["Theme 1", "Theme 2"],
    "behavioral_or_emotional_tone": "Anxious / Assertive / Collaborating / Avoidant",
    "cognitive_markers": {
        "resistance_points": "Areas where the speaker was guarded or hesitant",
        "engagement_level": "High / Medium / Low"
    },
    "action_items": [
        "Specific next steps or follow-ups extracted from the dialogue"
    ]
}
"""

@app.on_event("startup")
def load_whisper():
    global whisper_model
    print("Loading local Whisper model onto CPU/GPU...")
    # 'base' or 'tiny' works beautifully for fast, lightweight local processing
    whisper_model = whisper.load_model("base")
    print("Local transcription engine ready!")

@app.get("/")
async def root():
    return RedirectResponse(url="/docs")

@app.post("/api/v1/analyze-audio")
async def analyze_audio(file: UploadFile = File(...)):
    global whisper_model
    
    # Updated to explicitly support video files like MP4 along with raw audio
    allowed_extensions = ('.wav', '.mp3', '.m4a', '.ogg', '.mp4', '.mkv', '.mov')
    if not file.filename.lower().endswith(allowed_extensions):
        raise HTTPException(
            status_code=400, 
            detail="Unsupported file format. Please upload a standard audio file or an MP4/MKV video stream."
        )

    try:
        # Save uploaded file contents temporarily to disk for Whisper processing
        temp_file_path = f"temp_{file.filename}"
        with open(temp_file_path, "wb") as f:
            f.write(await file.read())

        print("Extracting audio tracks and transcribing locally...")
        # Whisper automatically uses ffmpeg under the hood to isolate the audio track from the MP4 container
        transcription_result = whisper_model.transcribe(temp_file_path)
        raw_transcript = transcription_result.get("text", "").strip()

        # Clean up the temporary file immediately
        import os
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

        # ... (rest of your LLM processing payload logic stays exactly the same)

        if not raw_transcript:
            return JSONResponse(status_code=422, content={"status": "error", "message": "Audio file yielded no discernible text transcript."})

        # Prompt focusing on semantic and behavioral dialogue synthesis
        prompt = (
            "You are an expert conversational analyst and cognitive processing framework. "
            "Analyze the following raw transcript of a session/interview. Extract themes, behavioral patterns, and structured conclusions. "
            f"Output strictly valid JSON conforming exactly to this schema structural layout:\n{INSIGHT_SCHEMA}\n"
            "Do not output markdown code blocks (like ```json), no wrappers, no intro text. Output raw JSON only.\n\n"
            f"TRANSCRIPT:\n{raw_transcript}"
        )

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.3
            }
        }

        # Send transcription results to remote server for heavy linguistic analysis
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_API_URL, 
            data=data, 
            headers={"Content-Type": "application/json"}
        )

        with urllib.request.urlopen(req, timeout=60) as response:
            res_body = json.loads(response.read().decode("utf-8"))
            output_text = res_body.get("message", {}).get("content", "").strip()

        # Sanitize code blocks
        if output_text.startswith("```json"):
            output_text = output_text.split("```json")[1].split("```")[0].strip()
        elif output_text.startswith("```"):
            output_text = output_text.split("```")[1].split("```")[0].strip()

        structured_insights = json.loads(output_text)
        return JSONResponse(content={
            "status": "success", 
            "transcript": raw_transcript,
            "insights": structured_insights
        })

    except urllib.error.URLError as ue:
        return JSONResponse(status_code=503, content={"status": "error", "message": "Failed to connect to remote GPU host.", "details": str(ue.reason)})
    except json.JSONDecodeError:
        return JSONResponse(status_code=422, content={"status": "error", "message": "Failed to parse behavioral analysis summary into JSON.", "raw_output": output_text})
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

if __name__ == "__main__":
    import uvicorn
    # Launched on alternative port 5003 to prevent generic socket port blocking
    uvicorn.run(app, host="0.0.0.0", port=5003)