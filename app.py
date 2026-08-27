import streamlit as st
import pandas as pd
import joblib

# Cargar el escalador y el modelo entrenado
@st.cache_resource
def load_model_and_scaler():
    try:
        scaler = joblib.load('minmax_scaler_fitted.joblib')
        model = joblib.load('poly_regression_degree3_model.joblib')
        return scaler, model
    except FileNotFoundError:
        st.error("Error: Asegúrate de que 'minmax_scaler_fitted.joblib' y 'poly_regression_degree3_model.joblib' existen en el directorio actual.")
        st.stop()

scaler, model = load_model_and_scaler()

st.title('Predicción del Precio de la Vivienda en California')
st.write('Introduce las características de la vivienda para predecir su valor.')

# Entradas del usuario
med_inc = st.slider('Ingreso Medio por Bloque (MedInc)', 0.0, 15.0, 3.5, 0.1)
ave_rooms = st.slider('Promedio de Habitaciones (AveRooms)', 0.0, 10.0, 5.0, 0.1)
ave_bedrms = st.slider('Promedio de Dormitorios (AveBedrms)', 0.0, 5.0, 1.0, 0.1)
ave_occup = st.slider('Promedio de Ocupantes (AveOccup)', 0.0, 10.0, 2.5, 0.1)
latitude = st.slider('Latitud (Latitude)', 32.0, 42.0, 34.0, 0.01)

# Crear un DataFrame con los datos de entrada
input_data = pd.DataFrame({
    'MedInc': [med_inc],
    'AveRooms': [ave_rooms],
    'AveBedrms': [ave_bedrms],
    'AveOccup': [ave_occup],
    'Latitude': [latitude]
})

st.subheader('Características de la Vivienda Introducidas:')
st.write(input_data)

if st.button('Predecir Precio'):
    # Escalar los datos de entrada
    scaled_input = scaler.transform(input_data)
    scaled_input_df = pd.DataFrame(scaled_input, columns=input_data.columns)

    # Realizar la predicción
    predicted_price_scaled = model.predict(scaled_input_df)

    # La variable objetivo 'MedHouseVal' está en cientos de miles de dólares, multiplicamos para el valor real
    predicted_price = predicted_price_scaled[0] * 100000

    st.subheader('Predicción:')
    st.success(f'El precio predicho de la vivienda es: ${predicted_price:,.2f}')
