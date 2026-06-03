import streamlit as st
import joblib
import numpy as np

# CONFIG
st.set_page_config(page_title="Status Gizi Anak", layout="wide")

# LOAD MODEL
model_wfa = joblib.load('lr_wfa.pkl')
model_hfa = joblib.load('lr_hfa.pkl')
model_wfh = joblib.load('lr_wfh.pkl')

label_wfa = {
    0: "Kekurangan Berat Badan",
    1: "Normal",
    2: "Gizi Buruk",
    3: "Kelebihan Gizi"
}

label_hfa = {
    0: "Tidak Stunting",
    1: "Stunting"
}

label_wfh = {
    0: "Sangat Kurus",
    1: "Kurus",
    2: "Normal",
    3: "Obesitas"
}

st.markdown("""
<style>

/* Background utama */
.stApp {
    background: linear-gradient(135deg, #e6f4f1, #cceae5);
}

/* Judul */
h1 {
    color: #1f6f78;
}

/* Card hasil */
.card {
    padding: 20px;
    border-radius: 20px;
    background: white;
    box-shadow: 0px 6px 15px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}

/* Judul hasil */
.result {
    font-size: 22px;
    font-weight: bold;
    color: #2c7a7b;
}

/* Tombol */
.stButton>button {
    background-color: #2c7a7b;
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    font-size: 16px;
}

.stButton>button:hover {
    background-color: #225e5f;
}

/* Slider warna */
.stSlider > div > div {
    color: #2c7a7b;
}

</style>
""", unsafe_allow_html=True)

# HEADER
st.title("Sistem Klasifikasi Status Gizi Anak")
st.write("Masukkan data anak untuk mengetahui status gizinya")

# LAYOUT
col1, col2 = st.columns(2)

with col1:
    st.markdown("###  Input Data Anak")

    age = st.slider("Umur (Bulan)", 0, 60, 24)
    weight = st.slider("Berat Badan (kg)", 1, 30, 10)
    height = st.slider("Tinggi Badan (cm)", 40, 150, 80)

    predict_btn = st.button(" Prediksi Sekarang")

with col2:
    st.markdown("###  Hasil Prediksi")

    if predict_btn:
        data = np.array([[age, weight, height]])

        pred_wfa = model_wfa.predict(data)[0]
        pred_hfa = model_hfa.predict(data)[0]
        pred_wfh = model_wfh.predict(data)[0]

        st.markdown(f"""
        <div class="card">
            <div class="result">Berat Badan terhadap Umur</div>
            <p>{label_wfa[pred_wfa]}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="card">
            <div class="result">Tinggi Badan terhadap Umur</div>
            <p>{label_hfa[pred_hfa]}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="card">
            <div class="result">Berat Badan terhadap Tinggi Badan</div>
            <p>{label_wfh[pred_wfh]}</p>
        </div>
        """, unsafe_allow_html=True)

        st.success(" Prediksi berhasil dilakukan")