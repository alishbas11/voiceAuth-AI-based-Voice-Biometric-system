import os
from dotenv import load_dotenv
import google.generativeai as genai

from flask import Flask, render_template, request, session
from utils.voice_auth import enroll_user, authenticate_user, get_registered_users


# Load variables from .env
load_dotenv()

# Get Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Check that the key was loaded
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY was not found. Check your .env file."
    )

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)

# Create Gemini model
genai_model = genai.GenerativeModel("gemini-3.6-flash")


app = Flask(__name__)

FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY")

if not FLASK_SECRET_KEY:
    raise RuntimeError("FLASK_SECRET_KEY not found")

app.secret_key = FLASK_SECRET_KEY
# a function to generate a challenge sentence for verification
def generate_challenge_sentence():
    prompt = (
        "Generate one short, random, simple English sentence "
        "(8-12 words) for a voice verification challenge. "
        "Return ONLY the sentence."
    )
    response = genai_model.generate_content(prompt)
    return response.text.strip()
    
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    username = request.form.get("username", "").strip()
    uploaded_files = request.files.getlist("voice_samples")

    if not username:
        return render_template(
            "register.html", message="Please enter a username.", message_type="error"
        )

    if not uploaded_files or uploaded_files[0].filename == "":
        return render_template(
            "register.html",
            message="Please upload at least one voice sample.",
            message_type="error",
        )

    allowed_extensions = {".wav", ".mp3"}
    for file in uploaded_files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in allowed_extensions:
            return render_template(
                "register.html",
                message=f"Unsupported file type: '{file.filename}'. Please upload .wav or .mp3 files only.",
                message_type="error",
            )

    saved_paths = []
    for i, file in enumerate(uploaded_files):
        filename = f"{username}_{i}.wav"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        saved_paths.append(filepath)

    try:
        enroll_user(username, saved_paths)
    except ValueError as e:
        return render_template("register.html", message=str(e), message_type="error")

    return render_template(
        "register.html",
        message=f"'{username}' registered successfully with {len(saved_paths)} sample(s)!",
        message_type="success",
    )


@app.route("/authenticate", methods=["GET", "POST"])
def authenticate():
    users = get_registered_users()
# get requestfor authenticate.html file 
    if request.method == "GET":
        sentence = generate_challenge_sentence()
        session["expected_sentence"] = sentence
        return render_template("authenticate.html", users=users, challenge_sentence=sentence, ttl=30)
        

    username = request.form.get("username", "").strip()


    uploaded_file = request.files.get("voice_sample")

    if not uploaded_file or uploaded_file.filename == "":
        return render_template(
            "authenticate.html",
            users=users,
            error="Please upload a voice sample.",
            selected_user=username,
        )

    ext = os.path.splitext(uploaded_file.filename)[1].lower()
    if ext not in {".wav", ".mp3"}:
        return render_template(
            "authenticate.html",
            users=users,
            error=f"Unsupported file type: '{uploaded_file.filename}'. Please upload a .wav or .mp3 file.",
            selected_user=username,
        )

    filepath = os.path.join(UPLOAD_FOLDER, "auth_temp.wav")
    uploaded_file.save(filepath)

    try:
        result = authenticate_user(username, filepath)
    except ValueError as e:
        return render_template(
            "authenticate.html", users=users, error=str(e), selected_user=username
        )

    if "error" in result:
        return render_template(
            "authenticate.html",
            users=users,
            error=result["error"],
            selected_user=username,
        )

    return render_template(
        "authenticate.html", users=users, result=result, selected_user=username
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
