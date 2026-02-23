import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import datetime

# --- Konfigurasi ---
DATASET_DIR = "dataset"
MODEL_PATH = "model_unquant.tflite"
LABELS_PATH = "labels.txt"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50

# --- Cek dataset ---
if not os.path.exists(DATASET_DIR):
    print(f"❌ Folder {DATASET_DIR} tidak ditemukan!")
    exit()

# --- Load dan Preprocessing Data ---
def load_dataset(dataset_dir, img_size=(224, 224)):
    images = []
    labels = []
    label_names = []
    
    print("📂 Memuat dataset...")
    
    # Ambil nama folder (nama orang)
    for person_name in sorted(os.listdir(dataset_dir)):
        person_dir = os.path.join(dataset_dir, person_name)
        
        if os.path.isdir(person_dir):
            print(f"  📁 {person_name}: ", end="")
            label_names.append(person_name)
            
            # Load semua gambar di folder orang tersebut
            for img_file in os.listdir(person_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(person_dir, img_file)
                    
                    # Baca dan preprocessing gambar
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, img_size)
                        img = img.astype('float32') / 255.0
                        
                        images.append(img)
                        labels.append(len(label_names) - 1)  # Index kelas
                        print("📷 ", end="")
                    else:
                        print(f"⚠️ Gagal baca {img_file} ", end="")
            
            print(f"\n     Total: {sum(1 for f in os.listdir(person_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')))} gambar")
    
    return np.array(images), np.array(labels), label_names

# --- Data Augmentation ---
def create_data_augmentation():
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])

# --- Build Model ---
def create_model(num_classes, img_size=(224, 224)):
    # Gunakan MobileNetV2 sebagai base model (lightweight)
    base_model = keras.applications.MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    base_model.trainable = False  # Freeze base model
    
    # Build model
    inputs = keras.Input(shape=(img_size[0], img_size[1], 3))
    x = create_data_augmentation()(inputs)
    x = base_model(x, training=False)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    return model, base_model

# --- Training ---
def train_model():
    print("=" * 60)
    print("🎯 FACE RECOGNITION TRAINING")
    print("=" * 60)
    
    # Load dataset
    X, y, label_names = load_dataset(DATASET_DIR, (IMG_SIZE, IMG_SIZE))
    
    if len(X) == 0:
        print("❌ Tidak ada gambar yang berhasil dimuat!")
        exit()
    
    print(f"\n✅ Total data: {len(X)} gambar")
    print(f"👥 Jumlah kelas: {len(label_names)}")
    print(f"📋 Kelas: {label_names}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Data training: {len(X_train)} gambar")
    print(f"📊 Data testing: {len(X_test)} gambar")
    
    # Create model
    print("\n🏗️  Membangun model...")
    model, base_model = create_model(len(label_names), (IMG_SIZE, IMG_SIZE))
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    checkpoint = keras.callbacks.ModelCheckpoint(
        "best_model.h5",
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    # Training Phase 1 (Frozen base)
    print("\n" + "=" * 60)
    print("🚀 TRAINING PHASE 1 (Feature Extraction)")
    print("=" * 60)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=20,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stopping]
    )
    
    # Unfreeze base model untuk fine-tuning
    print("\n🔓 Unfreezing base model untuk fine-tuning...")
    base_model.trainable = True
    
    # Fine-tuning dengan learning rate lebih kecil
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Training Phase 2 (Fine-tuning)
    print("\n" + "=" * 60)
    print("🎯 TRAINING PHASE 2 (Fine-tuning)")
    print("=" * 60)
    
    history_fine = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stopping]
    )
    
    # Evaluasi
    print("\n" + "=" * 60)
    print("📈 EVALUASI MODEL")
    print("=" * 60)
    
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"✅ Test Accuracy: {test_acc:.2%}")
    print(f"✅ Test Loss: {test_loss:.4f}")
    
    # Prediksi contoh
    print("\n🔍 Contoh Prediksi:")
    predictions = model.predict(X_test[:5])
    for i in range(5):
        pred_class = np.argmax(predictions[i])
        actual_class = y_test[i]
        confidence = predictions[i][pred_class]
        print(f"  Pred: {label_names[pred_class]} ({confidence:.0%}) | "
              f"Actual: {label_names[actual_class]}")
    
    # Save model dalam format Keras
    print("\n💾 Menyimpan model Keras...")
    model.save("face_model.h5")
    print("✅ Model disimpan sebagai 'face_model.h5'")
    
    # Convert ke TFLite
    print("\n🔄 Converting ke TensorFlow Lite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    with open(MODEL_PATH, 'wb') as f:
        f.write(tflite_model)
    print(f"✅ Model TFLite disimpan sebagai '{MODEL_PATH}'")
    
    # Save labels
    print("\n💾 Menyimpan labels...")
    with open(LABELS_PATH, 'w') as f:
        for label in label_names:
            f.write(label + '\n')
    print(f"✅ Labels disimpan sebagai '{LABELS_PATH}'")
    
    # Summary
    print("\n" + "=" * 60)
    print("🎉 TRAINING SELESAI!")
    print("=" * 60)
    print(f"📁 Model Keras: face_model.h5")
    print(f"📁 Model TFLite: {MODEL_PATH}")
    print(f"📁 Labels: {LABELS_PATH}")
    print(f"👥 Kelas yang dikenali: {', '.join(label_names)}")
    print("=" * 60)

if __name__ == "__main__":
    train_model()