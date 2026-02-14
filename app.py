import streamlit as st
import pandas as pd
import joblib
from babel.numbers import format_currency

st.set_page_config(page_title="Prediksi Harga Rumah", layout="centered")
st.title("Aplikasi Prediksi Harga Rumah")

# @st.cache_resource # Melakukan pembuatan cache, jadi kalau terjadi eksekusi berikutnya
                     # prograamnya dimbil dari cache tersebut
def load_assets():
  try: # di sini digunakan try karena bisa saja salah satu dari 4 variabel di bawah ada yg bermasalah
    model = joblib.load("models/random_forest_regressor_model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    feature_scaler = joblib.load("models/feature_scaler.pkl")
    price_scaler = joblib.load("models/price_scaler.pkl")
    return model, feature_columns, feature_scaler, price_scaler
  except:
    return None, None, None, None # menampilkan variabel yang Null jika ada variabel yang bermasalah

#load asset
model, feature_columns, feature_scaler, price_scaler = load_assets()

if model is None:
  st.error("Gagal Loading Model")
else:  #kalau asset sudah terload dengan normal dan baik
  st.markdown("""
  Masukkan informasi tentang properti di bawah ini untuk mendapatkan estimasi harga.
  Aplikasi ini menggunakan *machine learning* untuk melakukan prediksi data
  """) # """ itu artinya multi line string

  with st.form("prediction form"):
    st.header("Masukkan detail properti")

    col1, col2 = st.columns(2)
    with col1:
      area = st.number_input("Luas tanah (m2)", min_value=30.0,
                             max_value=1000.0, value=120.0, step=10.0)
      bedrooms = st.number_input("Jumlah Kamar Tidur", min_value=1,
                             max_value=10, value=3, step=1)
      garage = st.number_input("Kapasitas Garasi (untuk mobil)", min_value=0,
                             max_value=5, value=1, step=1)

    with col2:
      building_area = st.number_input("Luas bangunan (m2)", min_value=30.0,
                             max_value=800.0, value=90.0, step=10.0)
      bathrooms = st.number_input("Jumlah Kamar Mandi", min_value=1,
                             max_value=8, value=1, step=1)
      city = st.selectbox("Kota", ('Jakarta Selatan','Jakarta Timur',
                                      'Jakarta Barat','Jakarta Pusat', 'Depok','Bogor','Bekasi'
                                      ,'Tangerang','Tangerang Selatan'))
    submit_button = st.form_submit_button(label="Prediksi")


  if submit_button:
    try:
        input_data = {
          'area':[area],
          'building_area':[building_area],
          'bedrooms':[bedrooms],
          'bathrooms':[bathrooms],
          'garage':[garage],
          'city':[city]
        }

        # melakukan normalisasi data yang diinput oleh pengguna dengan scaler
        # yang kita pakai untuk melatih model kita

        input_df = pd.DataFrame(input_data)
        #scalingfeature
        input_df [['area','building_area']] = feature_scaler.transform(
            input_df[['area','building_area']])
        #one hot encoding
        input_df = pd.get_dummies(input_df,
                                  columns=['city','bedrooms',
                                           'bathrooms','garage'],
                                  prefix =['City','Bedroom','Bathroom','Garage'])
        # urutkan kolom menggunakan feature column, karena model ditraining dengan urutan
        #t ertentu, kalau urutan kolomnya berubah bisa saja nanti modelnya salah nebak

        #feature column
        input_processed = input_df.reindex(columns=feature_columns, fill_value=0)

        # prediksi (panggil model)
        scaled_prediction = model.predict(input_processed)
        original_price = price_scaler.inverse_transform(scaled_prediction.reshape(-1, 1))[0][0] * 1000000
        # inverse transdorm haanya menerima dala mbentuk matrik (2d) maka kita pakasa ubah sclaed prediction yang awalnya 1d jadi 2d, tapi karena hanya
        # ada 1 data maka [0] adalah kolom ke 1 dan [0] berikutnya adalah baris kedua

        #format rupiah
        original_price = format_currency(original_price, "IDR", locale="id_ID")

        st.success("Alhamdulillah, Prediksi Berhasil")
        st.metric(
            label="Estimasi Harga Prediksi",
            value=original_price
        )


    except Exception as e:
      st.error(f"Terjadi Kesalahan {e}")
      st.error(f"{scaled_prediction}")
