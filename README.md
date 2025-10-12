
# 📱 Smartphone Addiction Level Predictor

This project predicts the **level of smartphone addiction** (Low / Medium / High) among students based on their daily habits, lifestyle, and digital usage patterns.  
It uses **Machine Learning (Random Forest)** and a **Streamlit web app** for an interactive experience.

---

## 🚀 Features

- 🎛️ Interactive sliders for user input  
- 🔮 Predicts smartphone addiction level  
- ⚙️ Built with Scikit-learn Pipeline (no feature mismatch errors)  
- 🧠 Uses OneHotEncoder, StandardScaler & RandomForestClassifier  
- 📊 Deployed with Streamlit  

---

## 🧩 Tech Stack

| Tool | Purpose |
|------|----------|
| 🐍 Python | Core language |
| ⚗️ Scikit-learn | ML model, preprocessing |
| 📊 Pandas / NumPy | Data manipulation |
| 🌐 Streamlit | Web app interface |
| 🧠 Pickle | Model persistence |

---

## 📁 Project Structure

```

Predict_youth_phone_addict/
│
├── app/
│   ├── main.py                 # Streamlit frontend
│   ├── test.py                 # Quick local test
│   ├── models/
│   │   ├── best_model.pkl
│   │   ├── preprocessor.pkl
│   │   └── label_encoder.pkl
│   └── README.md               # This file
│
├── train_final.ipynb           # Full model training notebook
├── your_dataset.csv            # Training dataset
└── requirements.txt            # Dependencies

````

---

## 🧠 How It Works

1. The dataset is preprocessed using a **ColumnTransformer** with:
   - `OneHotEncoder` for categorical features  
   - `StandardScaler` for numeric features  

2. The processed data is passed into a **Random Forest Classifier**.  
3. During prediction, the same preprocessor is applied to new input data, ensuring perfect feature alignment.

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repo
```bash
git clone https://github.com/maroof2424/Predict_youth_phone_addict.git
cd Predict_youth_phone_addict/app
````

### 2️⃣ Create & activate virtual environment

```bash
conda create -n phone_addict python=3.10
conda activate phone_addict
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run Streamlit app

```bash
streamlit run main.py
```

---

## 🧾 Example Input

| Feature                | Example Value |
| ---------------------- | ------------- |
| Age                    | 17            |
| Gender                 | Male          |
| Daily Usage Hours      | 6             |
| Sleep Hours            | 7             |
| Screen Time Before Bed | 1             |
| Time on Social Media   | 3             |

---

## 📊 Example Output

> **Predicted Addiction Level: HIGH 🚨**

✅ Suggestion: Limit gaming/social media use and increase offline social activities.

---

## 🧰 Requirements

```text
pandas
numpy
scikit-learn
streamlit
```

---

## 🧑‍💻 Author

**Maroof**
📍 Python Developer | ML Enthusiast
🌐 GitHub: [@maroof2424](https://github.com/maroof2424)

---

## ⭐ Future Improvements

* Add deep learning model comparison
* Integrate Firebase for user data tracking
* Deploy on Hugging Face or Streamlit Cloud

---
