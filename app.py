from flask import Flask, render_template, request, redirect, session, flash, url_for, send_from_directory
import sqlite3
import os
import base64
import datetime
from flask import jsonify
from predict_model import predict_image

app = Flask(__name__)
app.secret_key = "demorph"

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def get_db_connection():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("detect"))

    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE email=? AND password=?", (email, password)).fetchone()
        conn.close()

        if user:
            session["user"] = email
            session["name"] = user["name"]
            return redirect(url_for("detect"))
        else:
            flash("Invalid email or password", "error")

    return render_template("login.html")

@app.route("/signup", methods=["POST"])
def signup():
    name = request.form.get("name")
    email = request.form.get("email")
    password = request.form.get("password")

    conn = get_db_connection()
    try:
        conn.execute("INSERT INTO users (name, email, password) VALUES (?, ?, ?)", (name, email, password))
        conn.commit()
        flash("Signup successful! Please log in.", "success")
    except sqlite3.IntegrityError:
        flash("Email already exists", "error")
    finally:
        conn.close()

    return redirect(url_for("login"))

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

@app.route("/api/detect", methods=["POST"])
def api_detect():
    if "user" not in session:
        return jsonify({"success": False, "error": "Unauthorized"}), 401
        
    file = request.files.get("image")
    camera_image = request.form.get("camera_image")
    
    filename = None
    path = None
    
    # Save image
    if file and file.filename != "":
        filename = file.filename
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(path)
    elif camera_image:
        header, encoded = camera_image.split(",", 1)
        file_ext = header.split(";")[0].split("/")[1]
        filename = f"camera_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.{file_ext}"
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        with open(path, "wb") as f:
            f.write(base64.b64decode(encoded))
            
    if not path:
        return jsonify({"success": False, "error": "No image provided"})
        
    try:
        # Predict
        result, score = predict_image(path)
        score_val = float(score) if score is not None else 0.0
        
        conn = get_db_connection()
        conn.execute(
            "INSERT INTO history (user_email, image_name, heatmap_name, score, result) VALUES (?, ?, ?, ?, ?)",
            (session["user"], filename, None, score_val, result)
        )
        conn.commit()
        conn.close()
        
        return jsonify({
            "success": True,
            "score": score_val,
            "result": result,
            "image": filename
        })
        
    except ValueError as ve:
        # Handle "No face detected" clean exit without crashing
        if os.path.exists(path):
            os.remove(path)
        return jsonify({"success": False, "error": str(ve)})
    except Exception as e:
        if os.path.exists(path):
            os.remove(path)
        return jsonify({"success": False, "error": f"Prediction error: {str(e)}"})


@app.route("/detect", methods=["GET", "POST"])
def detect():
    if "user" not in session:
        return redirect(url_for("login"))
    # We leave the POST route logic here just as a fallback or in case it's used elsewhere,
    # but the frontend will now strictly use /api/detect.

    result = None
    score = None
    image = None

    if request.method == "POST":
        file = request.files.get("image")
        camera_image = request.form.get("camera_image")

        filename = None
        path = None

        if file and file.filename != "":
            filename = file.filename
            path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(path)
        elif camera_image:
            header, encoded = camera_image.split(",", 1)
            file_ext = header.split(";")[0].split("/")[1]
            filename = f"camera_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.{file_ext}"
            path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            with open(path, "wb") as f:
                f.write(base64.b64decode(encoded))

        if path:
            try:
                result, score = predict_image(path)
                score_val = float(score) if score is not None else 0.0
                image = filename
                
                conn = get_db_connection()
                conn.execute(
                    "INSERT INTO history (user_email, image_name, score, result) VALUES (?, ?, ?, ?)",
                    (session["user"], image, score_val, result)
                )
                conn.commit()
                conn.close()
            except Exception as e:
                flash(f"Error during prediction: {e}", "error")

    return render_template("detect.html", result=result, score=score, image=image)

@app.route("/api/history/<int:record_id>", methods=["DELETE"])
def delete_history_record(record_id):
    if "user" not in session:
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    
    conn = get_db_connection()
    record = conn.execute("SELECT * FROM history WHERE id=? AND user_email=?", (record_id, session["user"])).fetchone()
    
    if record:
        # Delete from DB
        conn.execute("DELETE FROM history WHERE id=?", (record_id,))
        conn.commit()
        conn.close()
        
        # Delete original image
        img_path = os.path.join(app.config["UPLOAD_FOLDER"], record["image_name"])
        if os.path.exists(img_path):
            os.remove(img_path)
            
        # Delete heatmap image
        if record["heatmap_name"]:
            hm_path = os.path.join(app.config["UPLOAD_FOLDER"], record["heatmap_name"])
            if os.path.exists(hm_path):
                os.remove(hm_path)
                
        return jsonify({"success": True})
    
    conn.close()
    return jsonify({"success": False, "error": "Record not found"}), 404


@app.route("/history")
def history():
    if "user" not in session:
        return redirect(url_for("login"))
    
    conn = get_db_connection()
    records = conn.execute("SELECT * FROM history WHERE user_email=? ORDER BY timestamp DESC", (session["user"],)).fetchall()
    conn.close()

    return render_template("history.html", records=records)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == "__main__":
    app.run(debug=True)