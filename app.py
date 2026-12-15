import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.set_page_config(page_title="NH3 Emission Predictor", layout="wide")

st.title("🍃 NH3 Clean Method Predictor (PCA Optimized)")
st.write('''
This app uses a Machine Learning model trained on **10 Principal Components**
obtained from 177 raw variables to predict NH3 concentration in Clean Coke Oven Gas (COG).
''')

# Load the saved model and preprocessor
@st.cache_resource
def load_model():
    with open('nh3_pca_pipeline.sav', 'rb') as f:
        data = pickle.load(f)
    return data['pipeline'], data['feature_names']

try:
    pipeline, feature_names = load_model()
    st.success("Model pipeline successfully loaded!")
except Exception as e:
    st.error(f"Error loading model file: {e}")
    st.stop()

tab1, tab2 = st.tabs(["Direct PC Sliders", "Batch CSV Upload (All 177 features)"])

with tab1:
    st.subheader("Predict via Principal Components")
    st.write("Adjust the slider values for the top 10 principal components to see how the predicted NH3 shifts.")

    col1, col2 = st.columns(2)
    pc_inputs = []
    for i in range(10):
        with col1 if i < 5 else col2:
            val = st.slider(f"Principal Component {i+1}", min_value=-20.0, max_value=20.0, value=0.0, step=0.1)
            pc_inputs.append(val)

    if st.button("Predict NH3 Concentration (PC Input)"):
        # Directly feed the 10 components to the regressor step inside the pipeline
        regressor = pipeline.named_steps['regressor']
        prediction = regressor.predict(np.array([pc_inputs]))[0]

        st.metric(label="Predicted NH3 Concentration", value=f"{prediction:.2f} mg/Nm3")

with tab2:
    st.subheader("Batch Upload & Spatial Projection")
    st.write("Upload a CSV containing the raw 177 operational variables to perform scale transformations and PCA mapping automatically.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            # Ensure all required features are present
            missing_cols = [col for col in feature_names if col not in input_df.columns]

            if missing_cols:
                st.warning(f"Your uploaded CSV is missing {len(missing_cols)} required operational columns. Standard imputations will be applied.")
                for col in missing_cols:
                    input_df[col] = 0.0

            # Reorder columns to match original training schema
            aligned_df = input_df[feature_names].fillna(0.0)

            predictions = pipeline.predict(aligned_df)
            input_df['Predicted_NH3'] = predictions

            st.write("### Prediction Results Preview:")
            st.dataframe(input_df[['Predicted_NH3'] + [c for c in input_df.columns if c != 'Predicted_NH3']].head(20))

            # Export result to download
            csv_data = input_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Predictions CSV", data=csv_data, file_name="nh3_predictions.csv", mime="text/csv")

        except Exception as ex:
            st.error(f"Processing error: {ex}")
