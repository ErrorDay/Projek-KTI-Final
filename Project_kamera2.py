import cv2
import numpy as np
import os
import datetime
import tensorflow as tf

# --- Konfigurasi ---
MODEL_PATH = "model_unquant.tflite"
LABELS_PATH = "labels.txt"
CONFIDENCE_THRESHOLD = 0.6  # Threshold untuk mengenali wajah
BOX_COLOR = (0, 255, 0)  # Warna bounding box (Hijau - BGR)

# --- Cek file ada ---
if not os.path.exists(MODEL_PATH):
    print(f"❌ File model {MODEL_PATH} tidak ditemukan!")
    exit()
if not os.path.exists(LABELS_PATH):
    print(f"❌ File label {LABELS_PATH} tidak ditemukan!")
    exit()

# --- Muat label ---
with open(LABELS_PATH, "r") as f:
    labels = [line.strip() for line in f.readlines()]

# --- Muat model TFLite ---
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_shape = input_details[0]['shape']
_, height, width, _ = input_shape  # misalnya (1, 224, 224, 3)

# --- Muat Face Cascade (Untuk Deteksi Wajah) ---
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# --- Buka kamera laptop ---
camera = cv2.VideoCapture(0)

# Set resolusi kamera (opsional)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    print("❌ Gagal membuka kamera laptop!")
    print("💡 Pastikan kamera terhubung dan tidak digunakan aplikasi lain.")
    exit()

print("✅ Model dimuat dengan sukses!")
print(f"📷 Input Shape Model: {width}x{height}")
print(f"🎯 Confidence Threshold: {CONFIDENCE_THRESHOLD:.0%}")
print("📹 Kamera laptop aktif...")
print("🎮 Tekan 'q' untuk keluar")
print("-" * 50)

while True:
    ret, frame = camera.read()
    if not ret:
        print("⚠️ Gagal membaca frame dari kamera")
        break

    now = datetime.datetime.now()
    timestamp_str = now.strftime("%A, %d %B %Y %H:%M:%S")

    # Flip frame secara horizontal (mirror effect)
    frame = cv2.flip(frame, 1)

    # --- Deteksi Wajah ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Deteksi dan prediksi untuk setiap wajah yang terdeteksi
    for (x, y, w, h) in faces:
        # Crop wajah dengan padding
        padding = 20
        x1, y1 = max(0, x - padding), max(0, y - padding)
        x2, y2 = min(frame.shape[1], x + w + padding), min(frame.shape[0], y + h + padding)
        
        face_roi = frame[y1:y2, x1:x2]

        # --- Preprocessing: resize & normalisasi ---
        resized = cv2.resize(face_roi, (width, height))
        input_data = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0

        # --- Prediksi ---
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])[0]

        # --- Ambil hasil tertinggi ---
        index = np.argmax(output_data)
        confidence = output_data[index]
        
        # --- Tentukan label berdasarkan threshold ---
        if confidence >= CONFIDENCE_THRESHOLD:
            class_name = labels[index] if index < len(labels) else "Unknown"
        else:
            class_name = "Unknown"
            confidence = 0.0  # Reset confidence jika di bawah threshold

        # --- Gambar bounding box (SATU WARNA) ---
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

        # --- Tampilkan label DI ATAS bounding box (TANPA BACKGROUND) ---
        label_text = f"{class_name}: {confidence:.0%}"
        
        cv2.putText(
            frame, 
            label_text, 
            (x1, y1 - 10), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            BOX_COLOR, 
            2
        )

    # Jika tidak ada wajah terdeteksi
    if len(faces) == 0:
        cv2.putText(
            frame, 
            "Tidak ada wajah terdeteksi", 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (100, 100, 100), 
            2
        )

    # --- Tampilkan timestamp di pojok kanan bawah ---
    cv2.putText(
        frame, 
        timestamp_str, 
        (10, frame.shape[0] - 10), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.5, 
        (0, 0, 0), 
        2
    )

    # --- Tampilkan instruksi ---
    cv2.putText(
        frame, 
        "Tekan 'q' untuk keluar", 
        (10, frame.shape[0] - 35), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.5, 
        (0, 0, 0), 
        2
    )

    # --- Tampilkan frame ---
    cv2.imshow("Face Recognition - Kamera Laptop", frame)

    # Keluar jika tekan 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
camera.release()
cv2.destroyAllWindows()
print("\n✅ Program ditutup dengan baik.")