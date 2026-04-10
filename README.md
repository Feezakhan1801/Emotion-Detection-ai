# 🎭 Emotion Detection AI (Real-Time + Web App)

🚀 **Turn facial expressions into emotions using Deep Learning!**
This project detects human emotions from images, uploaded files, and even **real-time webcam feed** using a Convolutional Neural Network (CNN).

---

## 🔥 Demo Features

✨ Upload an image → Get emotion prediction
🎥 Real-time webcam emotion detection
🌐 Interactive web app using Streamlit
🧠 Deep Learning model trained on 7 emotions

---

## 🧠 Emotions Detected

* 😡 Angry
* 🤢 Disgust
* 😨 Fear
* 😄 Happy
* 😐 Neutral
* 😢 Sad
* 😲 Surprise

---

## 🏗️ Tech Stack

* Python 🐍
* TensorFlow / Keras 🤖
* OpenCV 👁️
* Streamlit 🌐
* NumPy

---

## 📁 Project Structure

```
Emotion-Detection/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── model/
│   └── emotion_model.h5
│
├── train.py        # Model training script
├── app.py          # Streamlit web app
├── realtime.py     # Webcam emotion detection
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/emotion-detection.git
cd emotion-detection
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv myvenv
myvenv\Scripts\activate   # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️‍♀️ Train the Model

```bash
python train.py
```

👉 This will:

* Train CNN model
* Save model as `model/emotion_model.h5`

---

## 🌐 Run Web App (Streamlit)

```bash
streamlit run app.py
```

📌 Upload an image and detect emotion instantly!

---

## 🎥 Real-Time Emotion Detection

```bash
python realtime.py
```

📌 Press **Q** to quit webcam

---

## 🚀 Model Architecture

* 3 Convolutional Layers (32 → 128 filters)
* MaxPooling Layers
* Fully Connected Dense Layer
* Dropout (for overfitting control)
* Softmax Output

---

## 📊 Model Performance

* ✅ Training Accuracy: ~80%
* ✅ Validation Accuracy: ~78%
* 📈 Improved using:

  * Data Augmentation
  * Dropout
  * Batch Normalization (in improved version)

---

## 🔥 Future Improvements

* 🔼 Increase accuracy using Transfer Learning (ResNet / MobileNet)
* 🎯 Face detection improvements
* 🌍 Deploy on cloud (Streamlit Cloud / AWS)
* 📱 Convert into mobile app

---

## 💡 Why This Project?

✔️ Beginner-friendly Deep Learning project
✔️ Great for AI/ML portfolio
✔️ Real-world application (emotion recognition)
✔️ Covers end-to-end pipeline (training → deployment)

---

## 🤝 Contributing

Pull requests are welcome!
If you find any bugs or improvements, feel free to open an issue.

---

## ⭐ Show Some Love

If you like this project:

🌟 Star this repo
🍴 Fork it
📢 Share it

---

## 👩‍💻 Author

**Feeza Pathan**
Aspiring AI/ML Engineer 🚀

---

## 📬 Connect With Me

* LinkedIn: https://www.linkedin.com/in/feeza-pathan-35802826a/
* GitHub: https://github.com/Feezakhan1801

---

## ⚡ Fun Fact

Your face reveals more than you think… this AI can read it 😄
