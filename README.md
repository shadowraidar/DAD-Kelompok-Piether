# Agrofood Emission Analytics

Dashboard Streamlit berdasarkan Agrofood_Lengkap.ipynb, dijalankan ulang dengan CSV asli.

## Deploy
1. Ekstrak ZIP. Upload seluruh isi folder ke root repository GitHub (bukan file ZIP).
2. Commit changes.
3. Buka https://share.streamlit.io/ dan Create app > deploy dari GitHub.
4. Repository: pilih repository Anda; branch: main; main file path: app.py.
5. Pada Advanced settings, pilih Python 3.12 atau 3.13 jika tersedia, lalu Deploy.

## File
- app.py: dashboard.
- requirements.txt: dependencies (versi scikit-learn harus sama dengan model).
- agrofood_cleaned.csv: 420 x 32, data historis.
- agrofood_prepared.csv: 420 x 45, fitur historis dan wilayah.
- hasil_prediksi_agrofood.csv: 60 prediksi uji dan 20 proyeksi.
- model_validation.csv / model_test.csv: metrik dari notebook.
- model.pkl: Regresi Linear, refit pada 360 observasi 2003–2020 untuk proyeksi. Hanya memuat pickle dari sumber tepercaya.

## Lokal
python -m pip install -r requirements.txt
python -m streamlit run app.py

Catatan: 2021 adalah proyeksi historis (bukan data aktual). Satuan emisi mengikuti dataset; unit absolut belum dikonfirmasi. Model evaluasi dan model proyeksi berbeda dalam periode fit. Dataset asli dan notebook tidak wajib diunggah untuk deployment. Pastikan hak berbagi data sebelum memilih repository Public.
