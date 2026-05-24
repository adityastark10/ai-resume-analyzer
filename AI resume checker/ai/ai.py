from flask import Flask, request, jsonify
from dotenv import load_dotenv
import os
from google import genai
import PyPDF2
from flask_cors import CORS   # 🔥 IMPORTANT (frontend connection)

# Load environment variables
load_dotenv()

# Create Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = Flask(__name__)
CORS(app)   # 🔥 allows frontend to call backend

# ------------------ ROUTE 1 (TEXT TEST - optional) ------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    text = data["text"]

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"Analyze this resume:\n{text}"
    )

    return jsonify({"result": response.text})


# ------------------ ROUTE 2 (PDF UPLOAD - MAIN) ------------------
@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["resume"]

    # Read PDF
    reader = PyPDF2.PdfReader(file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    # Send to Gemini
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"""You are an expert AI Resume Analyzer used by top recruiters.

Your job is to STRICTLY evaluate whether the input is a valid professional resume.

-----------------------------
STEP 1: VALIDATION
-----------------------------
First determine: Is this a real resume?

A valid resume MUST contain:
- Name or personal details
- Skills / Education / Experience / Projects
- Structured professional information

If the input is NOT a resume (random text, essay, notes, etc):

Return ONLY this JSON:
{{
  "valid": false,
  "message": "This is not a valid resume. Please upload a proper professional resume."
}}

-----------------------------
STEP 2: ANALYSIS (ONLY IF VALID)
-----------------------------

If it IS a valid resume, return JSON in this format:

{{
  "valid": true,
  "skills": [],
  "score": (number 0-100),
  "strengths": [],
  "weaknesses": [],
  "suggestions": []
}}

-----------------------------
SCORING RULES
-----------------------------
- Strong projects + skills → high score
- No details / weak structure → low score
- Be STRICT (like real recruiter)

-----------------------------
IMPORTANT RULES
-----------------------------
- Output ONLY JSON (no explanation, no markdown)
- Do NOT include ```json
- Be honest and strict

Resume to analyze:
{text}
"""
    )

    return jsonify({
        "result": response.text
    })


# ------------------ RUN SERVER ------------------
if __name__ == "__main__":
    app.run(port=5000)
