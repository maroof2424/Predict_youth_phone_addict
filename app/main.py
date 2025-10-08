import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Define the paths to your saved files
model_path = "models/best_model.pkl"
scaler_path = "models/scaler.pkl"
label_encoder_path = "models/label_encoder.pkl"
one_hot_encoder_path = "models/hot_encoder.pkl"
model_columns_path = "models/model_columns.pkl" # Path to the saved column list

# Load the saved model and preprocessors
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

except FileNotFoundError:
    st.error("Error: Model or scaler file not found. Please ensure 'models' and 'streamlit_artifacts' directories and their contents are in the correct path.")
    st.stop()
except Exception as e:
    st.error(f"An error occurred while loading model or scaler: {e}")
    st.stop()

# --- Streamlit App ---
st.title("Teen Phone Addiction Predictor")
st.write("Enter the details below to predict the phone addiction level.")

# --- Input Fields (based on features used in the final model) ---
# Identify original categorical and numerical columns from the training data used
# We need to reverse-engineer this based on the final model_columns and the original df

# Assuming the original categorical columns before one-hot encoding were:
# 'Gender', 'Location', 'School_Grade', 'Phone_Usage_Purpose'
# And the rest were numerical (excluding 'ID' and target variables)

# Get the numerical columns from the original dataframe that were NOT dropped
original_numerical_cols = ['Age', 'Daily_Usage_Hours', 'Sleep_Hours', 'Academic_Performance',
                           'Social_Interactions', 'Exercise_Hours', 'Anxiety_Level',
                           'Depression_Level', 'Self_Esteem', 'Parental_Control',
                           'Screen_Time_Before_Bed', 'Phone_Checks_Per_Day', 'Apps_Used_Daily',
                           'Time_on_Social_Media', 'Time_on_Gaming', 'Time_on_Education',
                           'Family_Communication', 'Weekend_Usage_Hours'] # These are the columns remaining in df after dropping in cell 048372c4

input_data = {}

st.header("Input Features")

for col in original_numerical_cols:
    # Determine appropriate input type based on column name or range if needed
    # For simplicity, using number_input for all numerical columns
    input_data[col] = st.number_input(f"Enter {col.replace('_', ' ')}", value=0.0)


# --- Prediction ---
if st.button("Predict Addiction Level"):
    # Create a DataFrame from user input
    user_df = pd.DataFrame([input_data])

    # Ensure the order of columns matches the training data before scaling
    # This is crucial because the scaler expects the same feature order
    # Since all features remaining are numerical, we just need to ensure the order
    user_df = user_df[original_numerical_cols]


    # Scale the numerical features
    # We need to make sure the scaler is applied to the correct columns.
    # Since all columns in user_df are numerical and in the correct order,
    # we can apply the scaler directly.
    try:
        user_scaled = scaler.transform(user_df)
        user_scaled_df = pd.DataFrame(user_scaled, columns=original_numerical_cols) # Convert back to DataFrame to maintain column names

        # Ensure the columns of the input data match the columns the model was trained on
        # This step is important if any one-hot encoded columns were present or if
        # the original numerical columns had a different order.
        # Since we dropped all original categorical features, the model was trained
        # only on the scaled numerical features. We just need to ensure the column order
        # is correct, which we handled above. The model_columns.pkl contains the
        # column names the model expects (which are the scaled numerical column names).

        # Create a dataframe with the exact columns the model expects, filled with 0s initially
        model_input_df = pd.DataFrame(0.0, index=[0], columns=model_columns)

        # Copy the scaled user data into the model input dataframe, aligning by column names
        for col in original_numerical_cols:
             if col in model_input_df.columns:
                 model_input_df[col] = user_scaled_df[col].iloc[0]
             else:
                 st.warning(f"Column '{col}' from user input not found in model training columns.")


        # Make prediction
        prediction = model.predict(model_input_df)

        # Debugging: Print the prediction value and type
        st.write(f"Model prediction (raw): {prediction}, Type: {type(prediction)}")

        # Decode the prediction - Removed inverse_transform as model seems to output strings directly
        # predicted_level = label_encoder.inverse_transform(prediction.astype(int))
        # Use the direct prediction output as it appears to be the decoded label
        predicted_level = prediction


        st.subheader("Predicted Phone Addiction Level:")
        st.write(f"The predicted phone addiction level is: **{predicted_level[0]}**")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")