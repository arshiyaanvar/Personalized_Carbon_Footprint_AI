# 🌍 Personalized Carbon Footprint AI System

An AI-powered system that predicts an individual's carbon footprint based on their lifestyle and provides personalized recommendations using Generative AI.

---

## 🚀 Problem Statement

Most people receive **generic advice** to reduce their carbon footprint.

❌ Not personalized  
❌ Not data-driven  
❌ Not actionable  

---

## 💡 Solution

This project builds an **AI system** that:

✅ Predicts carbon emissions using Machine Learning  
✅ Analyzes lifestyle habits  
✅ Generates **personalized suggestions** using LLM  
✅ Explains predictions using Explainable AI (SHAP)  

---

## 🧠 How It Works

### 1. User Input
User enters lifestyle details such as:
- Diet
- Transport habits
- Energy usage
- Waste management
- Daily activities

---

### 2. Data Processing
- Categorical data encoded using LabelEncoder
- Features aligned using saved column structure

---

### 3. ML Model Prediction
- Model used: **Random Forest Regressor**
- Predicts carbon emission value

---

### 4. Explainable AI
- SHAP (SHapley Additive exPlanations) used
- Shows which features impact carbon emission

---

### 5. AI Suggestions (GenAI)
- Uses LLM via API
- Generates personalized carbon reduction tips

---

### 6. UI Interface
- Built using **Streamlit**
- Interactive and user-friendly interface

---

## 🛠 Tech Stack

- Python  
- Pandas  
- NumPy  
- Scikit-learn (Random Forest Regressor)  
- Streamlit (UI)  
- SHAP (Explainable AI)  
- Groq API (LLaMA 3.1 - GenAI)  
- Joblib (Model Saving)  

---

## 📂 Project Structure

carbon_ai_project/
│
├── data/
│   └── carbon.csv
│
├── model/
│   ├── model.pkl
│   ├── encoders.pkl
│   └── columns.pkl
│
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── genai.py
│   ├── explain.py
│   └── check_accuracy.py
│
├── app.py
├── requirements.txt

---

## ⚙️ Installation & Setup

### 1. Clone the repository
git clone <-repo-link>
cd carbon_ai_project

---

### 2. Create virtual environment
python -m venv venv

Activate:

Windows:
venv\Scripts\activate

Mac/Linux:
source venv/bin/activate

---

### 3. Install dependencies
pip install -r requirements.txt

---

### 4. Train the model
cd src
python train.py

---

### 5. Run the app
cd ..
streamlit run app.py

---

## 📊 Model Performance

- Model: Random Forest Regressor  
- Evaluation Metric: **R² Score**  
- Achieved Score: **~0.97**

---

## 📌 Features

✔ Personalized carbon emission prediction  
✔ AI-generated sustainability tips  
✔ Explainable AI (feature importance)  
✔ Interactive UI  
✔ Real-time prediction  

---

## 🔮 Future Enhancements

- 🌐 Deploy as full-stack app (React + Flask)  
- 📊 Add real-time environmental data APIs  
- 📈 Advanced visualization dashboards  
- 👤 User login & tracking history  
- 🌍 Location-based carbon prediction  

---

## 🧠 Key Learnings

- End-to-end ML pipeline  
- Feature engineering & encoding  
- Model training and evaluation  
- API integration with LLM  
- Explainable AI using SHAP  

---

## 🤝 Contribution

Feel free to fork and improve the project!


⭐ If you like this project, give it a star!