import streamlit as st
import pandas as pd
import joblib

# Load model dan preprocessor
model = joblib.load('Churn/model/churn_model.pkl')
preprocessor = joblib.load('Churn/model/preprocessor.pkl')



# Fungsi prediksi churn
def predict_churn(df_input, threshold=0.5):
    processed = preprocessor.transform(df_input)
    proba = model.predict_proba(processed)[:, 1]
    pred_label = (proba >= threshold).astype(int)
    result_df = df_input.copy()
    result_df['Churn Probability'] = proba
    result_df['Predicted Churn'] = pred_label
    return result_df

# Streamlit UI
st.title("📊 Prediksi Risiko Churn Pelanggan")
st.markdown("Unggah file CSV yang berisi data pelanggan untuk memprediksi kemungkinan churn.")

# Upload file CSV
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    input_df = pd.read_csv(uploaded_file)

    # Tampilkan data awal
    st.subheader("🗂️ Data Pelanggan")
    st.dataframe(input_df)

    # Input threshold prediksi
    threshold = st.slider("🎯 Threshold prediksi churn", 0.0, 1.0, 0.5, 0.01)

    # Prediksi churn
    st.subheader("📈 Hasil Prediksi Churn")
    hasil_prediksi = predict_churn(input_df, threshold=threshold)
    st.dataframe(hasil_prediksi[['Churn Probability', 'Predicted Churn']])

    # Unduh hasil
    csv_output = hasil_prediksi.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Unduh Hasil Prediksi", data=csv_output, file_name="hasil_prediksi_churn.csv", mime='text/csv')
else:
    st.info("Silakan upload file CSV terlebih dahulu.")