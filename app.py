from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Agrofood Emission Analytics', page_icon='🌱', layout='wide')

@st.cache_data
def load_data():
    return (pd.read_csv(ROOT/'agrofood_cleaned.csv'),
            pd.read_csv(ROOT/'agrofood_prepared.csv'),
            pd.read_csv(ROOT/'hasil_prediksi_agrofood.csv'),
            pd.read_csv(ROOT/'model_validation.csv', index_col=0),
            pd.read_csv(ROOT/'model_test.csv', index_col=0))

@st.cache_resource
def load_model():
    return joblib.load(ROOT/'model.pkl')

clean, prepared, results, validation, test = load_data()
model = load_model()

def fmt(x, d=2):
    return f'{x:,.{d}f}'.translate(str.maketrans(',.', '.,'))

st.sidebar.title('🌱 Agrofood Analytics')
page = st.sidebar.radio('Navigasi', ['Overview', 'Data Preparation & EDA', 'Model Performance', 'Prediction'])
region = st.sidebar.selectbox('Wilayah', ['Semua wilayah']+sorted(clean.Region.unique().tolist()))
region_data = clean if region=='Semua wilayah' else clean[clean.Region.eq(region)]
country = st.sidebar.selectbox('Negara', ['Semua negara']+sorted(region_data.Area.unique().tolist()))
areas = region_data.Area.unique() if country=='Semua negara' else [country]
df = clean[clean.Area.isin(areas)]
pred = results[results.Area.isin(areas)]
uji = pred[pred.Jenis.eq('Uji historis')].copy()
proj = pred[pred.Jenis.eq('Proyeksi')].copy()
st.sidebar.caption('Satuan emisi mengikuti dataset asli; metadata satuan absolut belum terkonfirmasi.')
st.title('Agrofood Emission Analytics')
st.caption('Dasar Analitik Data | 20 negara terpilih | Aktual 2000–2020 | Proyeksi historis 2021')

if page == 'Overview':
    st.subheader('Business Understanding')
    st.write('Menganalisis tren emisi agrofood antarnegara dan memprediksi total emisi tahun berikutnya berdasarkan riwayat emisi. Data mencakup sampel purposif 20 negara, bukan representasi seluruh dunia.')
    a,b,c,d=st.columns(4)
    a.metric('Observasi',len(df)); b.metric('Negara',df.Area.nunique()); c.metric('Wilayah',df.Region.nunique()); d.metric('Periode','2000–2020')
    st.subheader('Tren emisi negara terpilih')
    st.line_chart(df.groupby('Year').total_emission.sum().rename('Total emisi'))
    st.subheader('Emisi aktual 2020 per negara')
    st.bar_chart(df[df.Year.eq(2020)].set_index('Area').total_emission.sort_values(ascending=False))
    st.caption('Agregat adalah jumlah negara dalam filter, bukan total resmi suatu wilayah.')
elif page == 'Data Preparation & EDA':
    st.subheader('Data Preparation')
    p=prepared[prepared.Area.isin(areas)]
    a,b,c,d=st.columns(4)
    a.metric('Baris cleaned',len(df)); b.metric('Kolom cleaned',df.shape[1]); c.metric('Kolom prepared',p.shape[1]); d.metric('Missing cleaned',int(df.isna().sum().sum()))
    st.write('Subset dipertahankan tanpa imputasi atau penghapusan outlier IQR. Nilai historis lag kosong pada awal periode karena belum tersedia riwayat; tidak diisi menggunakan data masa depan.')
    tab1,tab2,tab3=st.tabs(['Cleaned data','Prepared data','Eksplorasi'])
    with tab1: st.dataframe(df,hide_index=True)
    with tab2:
        st.dataframe(p,hide_index=True)
        st.write('Missing value pada fitur historis:')
        st.dataframe(p[['Emission_Lag1','Emission_Lag2','Emission_Lag3','Emission_Rolling_Avg3']].isna().sum().rename('Missing'))
    with tab3:
        variable=st.selectbox('Variabel numerik',[c for c in df.select_dtypes('number').columns if c!='Year'],index=list(c for c in df.select_dtypes('number').columns if c!='Year').index('total_emission'))
        st.line_chart(df.groupby('Year')[variable].mean().rename(variable))
        st.caption('Rata-rata per negara terpilih pada setiap tahun.')
        st.dataframe(df.select_dtypes('number').describe().T)
    st.download_button('Unduh cleaned data sesuai filter',df.to_csv(index=False),'agrofood_cleaned_filtered.csv','text/csv')
elif page == 'Model Performance':
    st.subheader('Modeling & Evaluation')
    st.write('Supervised learning – regression. Filter, embedded, dan wrapper memilih Emission_Lag1. Pembagian waktu: training 2003–2014, validation 2015–2017, test 2018–2020.')
    st.write('Regresi Linear dipilih karena memiliki RMSE validasi terendah di antara kandidat ML (Regresi Linear, KNN dan Decision Tree). Baseline tahun sebelumnya tetap menjadi pembanding dan unggul pada RMSE validasi.')
    st.caption('Tabel evaluasi berikut menggunakan keseluruhan 20 negara, tidak dipengaruhi filter sidebar.')
    a,b,c,d=st.columns(4)
    row=test.loc['Regresi Linear']; base=test.loc['Baseline tahun sebelumnya']
    a.metric('RMSE model',fmt(row.RMSE)); b.metric('RMSE baseline',fmt(base.RMSE)); c.metric('MAPE model',fmt(row['MAPE (%)'])+'%'); d.metric('R² model',fmt(row['R²'],4))
    st.write('**Perbandingan kandidat pada validasi**'); st.dataframe(validation.round(4)); st.bar_chart(validation.RMSE)
    st.write('**Evaluasi pada data uji**'); st.dataframe(test.round(4))
    st.info('RMSE model lebih rendah sekitar 1,26% dibanding baseline pada uji, tetapi MAPE baseline lebih rendah. Keunggulan model tidak berlaku pada semua metrik.')
    st.subheader('Aktual dan prediksi uji sesuai filter')
    st.line_chart(uji.groupby('Year')[['Emisi_Aktual','Prediksi_Model','Prediksi_Baseline']].sum())
    st.dataframe(uji,hide_index=True)
    st.caption('Uji adalah prediksi satu tahun ke depan dengan emisi aktual tahun sebelumnya, bukan proyeksi rekursif tiga tahun.')
else:
    st.subheader('Proyeksi 2021')
    st.write('Model proyeksi dilatih ulang menggunakan seluruh observasi modeling 2003–2020. Hasil berikut merupakan proyeksi berbasis data sampai 2020, bukan data aktual 2021.')
    st.dataframe(proj[['Area','Region','Year','Prediksi_Model','Prediksi_Baseline']],hide_index=True)
    st.bar_chart(proj.set_index('Area')[['Prediksi_Model','Prediksi_Baseline']])
    st.subheader('Simulasi prediksi satu tahun ke depan')
    area=st.selectbox('Pilih negara untuk nilai referensi',sorted(areas))
    last=float(clean.loc[clean.Area.eq(area)&clean.Year.eq(2020),'total_emission'].iloc[0])
    st.caption('Negara hanya menentukan nilai referensi; model menggunakan satu fitur emisi tahun sebelumnya.')
    lag=st.number_input('Emisi tahun sebelumnya (Emission_Lag1)',value=last,format='%.2f',step=1000.0)
    lower=float(prepared.dropna(subset=['Emission_Lag1','Emission_Lag2','Emission_Lag3']).Emission_Lag1.min())
    upper=float(prepared.dropna(subset=['Emission_Lag1','Emission_Lag2','Emission_Lag3']).Emission_Lag1.max())
    if not lower<=lag<=upper: st.warning('Input di luar rentang pelatihan. Hasil merupakan ekstrapolasi dan perlu kehati-hatian.')
    if st.button('Hitung prediksi',type='primary'):
        value=float(model.predict(pd.DataFrame({'Emission_Lag1':[lag]}))[0])
        a,b=st.columns(2); a.metric('Prediksi emisi tahun berikutnya',fmt(value)); b.metric('Baseline',fmt(lag))
        st.caption('Simulasi satu langkah, bukan prediksi terverifikasi untuk tahun kalender saat ini.')
    st.download_button('Unduh hasil prediksi sesuai filter',pred.to_csv(index=False),'hasil_prediksi_filtered.csv','text/csv')
