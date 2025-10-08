import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# --- Set up absolute paths (works locally & on deployment) ---
BASE_PATH = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_PATH, "models", "best_model.pkl")
scaler_path = os.path.join(BASE_PATH, "models", "scaler.pkl")
label_encoder_path = os.path.join(BASE_PATH, "models", "label_encoder.pkl")
one_hot_encoder_path = os.path.join(BASE_PATH, "models", "hot_encoder.pkl")
model_columns_path = os.path.join(BASE_PATH, "models", "model_columns.pkl")

# --- Debug info ---
st.write("🔍 Current working directory:", os.getcwd())
st.write("📁 Looking for model files in:", os.path.join(BASE_PATH, "models"))

if os.path.exists(os.path.join(BASE_PATH, "models")):
    st.write("✅ Files in models directory:", os.listdir(os.path.join(BASE_PATH, "models")))
else:
    st.error("❌ 'models' directory not found.")
    st.stop()

# --- Load model and preprocessors safely ---
try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    with open(label_encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    with open(one_hot_encoder_path, 'rb') as f:
        one_hot_encoder = pickle.load(f)
    with open(model_columns_path, 'rb') as f:
        model_columns = pickle.load(f)

    st.success("✅ Model and preprocessing files loaded successfully!")

except FileNotFoundError:
    st.error("🚨 Error: Model or scaler file not found. Make sure the 'models' directory and its contents exist in the deployed environment.")
    st.stop()
except Exception as e:
    st.error(f"💥 An unexpected error occurred while loading model files: {e}")
    st.stop()


# --- Streamlit App ---
st.title("📱 Teen Phone Addiction Predictor")
st.write("Fill out the fields below to predict the phone addiction level.")

# --- Input Fields ---
original_numerical_cols = [
    'Age', 'Daily_Usage_Hours', 'Sleep_Hours', 'Academic_Performance',
    'Social_Interactions', 'Exercise_Hours', 'Anxiety_Level',
    'Depression_Level', 'Self_Esteem', 'Parental_Control',
    'Screen_Time_Before_Bed', 'Phone_Checks_Per_Day', 'Apps_Used_Daily',
    'Time_on_Social_Media', 'Time_on_Gaming', 'Time_on_Education',
    'Family_Communication', 'Weekend_Usage_Hours'
]

input_data = {}
st.header("📊 Input Features")

for col in original_numerical_cols:
    input_data[col] = st.number_input(f"{col.replace('_', ' ')}", value=0.0)

# --- Prediction ---
if st.button("🔮 Predict Addiction Level"):
    try:
        user_df = pd.DataFrame([input_data])
        user_df = user_df[original_numerical_cols]  # Ensure correct order

        # Scale features
        user_scaled = scaler.transform(user_df)
        user_scaled_df = pd.DataFrame(user_scaled, columns=original_numerical_cols)

        # Prepare model input (match training columns)
        model_input_df = pd.DataFrame(0.0, index=[0], columns=model_columns)

        for col in original_numerical_cols:
            if col in model_input_df.columns:
                model_input_df[col] = user_scaled_df[col].iloc[0]
            else:
                st.warning(f"⚠️ Column '{col}' from user input not found in model training columns.")

        # Make prediction
        prediction = model.predict(model_input_df)
        predicted_level = prediction  # Assuming direct label output

        st.subheader("📈 Predicted Phone Addiction Level:")
        st.success(f"👉 {predicted_level[0]}")

    except Exception as e:
        st.error(f"💥 Error during prediction: {e}")
