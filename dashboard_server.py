from flask import Flask, request, jsonify, send_from_directory
import os, json, time
from flask_cors import CORS

app = Flask(__name__, static_folder=".")
CORS(app)

FALLS_FILE = "falls_live.json"

@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/api/falls", methods=["GET"])
def get_falls():
    if not os.path.exists(FALLS_FILE):
        return jsonify([])
    with open(FALLS_FILE, "r") as f:
        return jsonify(json.load(f))

@app.route("/api/upload", methods=["POST"])
def upload_fall():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Invalid JSON"}), 400

    fall = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ax": data.get("ax"),
        "ay": data.get("ay"),
        "az": data.get("az"),
        "probability": data.get("probability"),
        "image": data.get("image"),
    }

    falls = []
    if os.path.exists(FALLS_FILE):
        with open(FALLS_FILE, "r") as f:
            try:
                falls = json.load(f)
            except:
                falls = []

    falls.insert(0, fall)
    with open(FALLS_FILE, "w") as f:
        json.dump(falls, f, indent=2)

    print(f"[+] New fall uploaded at {fall['timestamp']}")
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    print("🌐 Dashboard server running at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
