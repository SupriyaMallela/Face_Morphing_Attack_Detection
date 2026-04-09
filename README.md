# DeMorph: AI-Powered Face Morphing Detection

DeMorph is a premium, web-based application designed to detect face-morphing artifacts in digital images. Built with an intuitive, dynamic user interface, it provides users with real-time feedback on the authenticity of a facial image using advanced deep learning techniques.

---

## 🌟 Key Features

### 1. **Advanced Detection Engine**
*   **Deep Learning Model:** At the core of the application is an `EfficientNetB0` neural network customized and trained specifically for identifying subtle digital manipulations in facial images.
*   **Test-Time Augmentation (TTA):** The system applies TTA (flipping, rotating, blurring, adding noise) during the prediction phase. By predicting across multiple augmented versions of the input image and averaging the score, the results are significantly more robust.
*   **Automatic Face Cropping:** Before analysis, images are passed through an OpenCV `Haar Cascade` classifier to detect and isolate the face. If no face is detected, the system intelligently rejects the image, ensuring the AI model only processes relevant facial data.

### 2. **Seamless User Experience**
*   **AJAX Processing:** Images and camera captures are sent to the AI processing backend seamlessly in the background (`/api/detect`). The results, including an animated authenticity score circle, update dynamically without requiring a page reload.
*   **Live Camera Capture:** Users can leverage their device's webcam directly from the dashboard to capture and analyze photos instantly.
*   **Premium UI/UX:** The entire interface features a state-of-the-art "glassmorphism" aesthetic, complete with dark-mode styling, dynamic hover effects, custom glowing cursors, and an interactive `tsparticles` neural-network background.

### 3. **User Management & History**
*   **Authentication Flow:** Secure login and registration system with SQLite backend.
*   **Scan History Dashboard:** Users can review all their previous scans. The history includes timestamps, results, and the original images.
*   **History Filtering & Management:** The history interface allows users to filter past scans by "Authentic" or "Morphed". It also features a sleek one-click deletion allowing users to permanently remove a scan from the database and free up storage space.

---

## 🛠️ Technology Stack

*   **Frontend:** HTML5, CSS3 (Vanilla Custom Utilities), Vanilla JavaScript, FontAwesome (Icons), tsParticles.
*   **Backend:** Python 3, Flask (Web Framework & Routing), SQLite (Database & User/History Management).
*   **AI / Machine Learning:** TensorFlow/Keras (EfficientNetB0 architecture), OpenCV (Computer Vision & Face Cropping), NumPy.

---

## 🚀 Setup & Installation

### Prerequisites
*   Python 3.8+ installed on your system.
*   A pre-trained weights file (`best_morph_model.weights.h5`) located in the project root directory.

### Installation Steps

1.  **Clone or Download the Repository:**
    Ensure you have all the provided files extracted to your working directory (`face_morphing`).

2.  **Install Required Dependencies:**
    Open your terminal or command prompt in the project folder and install the necessary Python libraries:
    ```bash
    pip install flask tensorflow opencv-python numpy
    ```

3.  **Initialize the Database:**
    Before running the app for the first time, you must initialize the SQLite database to create the `users` and `history` tables:
    ```bash
    python init_db.py
    ```

4.  **Run the Flask Application:**
    Start the local development server:
    ```bash
    python app.py
    ```

5.  **Access the Application:**
    Open your web browser and navigate to:
    `http://127.0.0.1:5000`

---

## 📁 Project Structure

*   `app.py`: The main Flask application routing and API endpoints. 
*   `predict_model.py`: The AI logic, including EfficientNet loading, face cropping, preprocessing, and test-time augmentation.
*   `init_db.py`: A utility script for setting up the SQLite database schema.
*   `database.db`: The local SQLite database (generated automatically).
*   `uploads/`: Directory where user-uploaded images and camera captures are temporarily stored.
*   `static/`
    *   `style.css`: The comprehensive custom stylesheet defining the premium UI.
*   `templates/`
    *   `base.html`: The HTML layout scaffolding used across all pages.
    *   `home.html`: The landing page with the particle background.
    *   `login.html` & `signup.html`: The authentication interfaces.
    *   `detect.html`: The main dashboard for uploading and analyzing images via AJAX.
    *   `history.html`: The user's scan history and management panel.
