import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
from flask import Flask, render_template, request
import os

# --- 1. Inisialisasi dan Pelatihan Model (Dijalankan sekali saat startup) ---

# Baca data CSV
# Vercel menjalankan script dari root folder, jadi path langsung ke file bisa digunakan
try:
    df = pd.read_csv('WineQT.csv')
except FileNotFoundError:
    # Jika dijalankan lokal, path mungkin relatif terhadap folder api
    # Namun untuk Vercel, file harus di root.
    # Kami akan mengasumsikan file berada di root untuk deployment.
    print("Error: WineQT.csv not found. Make sure it's in the root directory of your project.")
    exit()


# Tentukan fitur (X) dan target (y)
# Kolom 'Id' tidak relevan untuk prediksi
# Kolom 'quality' adalah target kita
features = [col for col in df.columns if col not in ['quality', 'Id']]
target = 'quality'

X = df[features]
y = df[target]

# Bagi data menjadi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Buat dan latih model ID3
# Kriteria 'entropy' adalah karakteristik dari algoritma ID3
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)

# Lakukan prediksi pada data uji untuk evaluasi
y_pred = model.predict(X_test)

# Hitung metrik performa model
accuracy = accuracy_score(y_test, y_pred)
# 'weighted' digunakan untuk F1-score karena ini adalah masalah klasifikasi multi-kelas
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"Model trained successfully. Accuracy: {accuracy:.4f}, F1-Score: {f1:.4f}")


# --- 2. Inisialisasi Aplikasi Flask ---

# Template dan static folder berada di luar folder 'api'
app = Flask(__name__, template_folder='../', static_folder='../')

# --- 3. Definisikan Rute (Routes) ---

@app.route('/')
def home():
    """Rute untuk halaman utama dengan form input."""
    # Kirim metrik performa dan daftar fitur ke template
    return render_template('index.html', accuracy=accuracy, f1_score=f1, features=features)

@app.route('/predict', methods=['POST'])
def predict():
    """Rute untuk memproses form dan menampilkan hasil prediksi."""
    if request.method == 'POST':
        # Ambil data input dari form
        input_features = {feature: float(request.form[feature]) for feature in features}
        
        # Buat DataFrame dari data input
        input_df = pd.DataFrame([input_features])
        
        # Lakukan prediksi
        prediction = model.predict(input_df)
        
        # Render kembali halaman utama dengan hasil prediksi
        return render_template('index.html', 
                               accuracy=accuracy, 
                               f1_score=f1, 
                               features=features, 
                               prediction=prediction[0])

# --- 4. Handler untuk Vercel ---
# Vercel memerlukan app.wsgi_app untuk menjalankan aplikasi Flask
# Tidak perlu diubah
app = app.wsgi_app