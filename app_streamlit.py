import streamlit as st
import pandas as pd
import joblib

model = joblib.load("mental.joblib")

st.title("Prediksi Kesehatan Mental Siswa SMK")

jurusan = st.pills(
    "Jurusan",
    ["Teknik Otomotif", "Teknik Mesin", "Akuntansi", "Tata Boga", "Multimedia"],
    default="Teknik Otomotif"
)

usia = st.slider("Usia", 15, 20, 16)
jenis_kelamin = st.pills("Jenis Kelamin", ["Laki-laki", "Perempuan"], default="Laki-laki")
pendapatan = st.pills("Pendapatan Keluarga", ["Rendah", "Menengah", "Tinggi"], default="Menengah")
lokasi = st.pills("Lokasi Sekolah", ["Urban", "Suburban", "Rural"], default="Suburban")
jam_hp = st.slider("Jumlah Jam HP Harian", 1, 12, 6)

if st.button("Prediksi", type="primary"):
    data_baru = pd.DataFrame([[
        jurusan, usia, jenis_kelamin, pendapatan, lokasi, jam_hp
    ]], columns=["Jurusan", "Usia", "Jenis Kelamin", "Pendapatan Keluarga", "Lokasi Sekolah", "Jumlah Jam HP Harian"])

    prediksi = model.predict(data_baru)[0]
    presentase = max(model.predict_proba(data_baru)[0])
    st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
    st.balloons()
