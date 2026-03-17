# End-to-End Sentiment Analysis Project

A production-ready NLP system that classifies text sentiment into Positive, Negative, or Neutral. Includes Data Exploratory Analysis (EDA), Text Preprocessing, Model Training & Comparison, Hyperparameter Tuning, and full deployment setup using FastAPI and Streamlit.

## Project Structure
```text
sentiment_analysis/
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── logger.py           # Logging module configuration
│   ├── data_loader.py      # Data fetching (Twitter Airline Sentiment dataset)
│   ├── preprocessing.py    # Text cleaning, NLTK tokenization & lemmatization
│   └── train.py            # EDA, Training, Evaluation, Model Selection & Saving
├── api/
│   ├── __init__.py
│   └── main.py             # FastAPI backend predicting sentiment
├── app/
│   ├── __init__.py
│   └── main.py             # Streamlit frontend for the user experience
├── models/                 # Generated directory for saved .pkl models
├── outputs/                # Generated directory for EDA plots & Confusion Matrices
└── logs/                   # Generated runtime application logs
```

## Local Setup Instructions

1. **Navigate to the created project directory:**
   ```bash
   cd sentiment_analysis
   ```

2. **Set up a Virtual Environment (Optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Core Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Execution Steps

### 1. Model Training & Pipeline Generation
Run the primary training module. This script will automatically:
- Download the dataset
- Execute Explanatory Data Analysis and save plots into `outputs/`
- Preprocess data (NLTK)
- Train & compare Naïve Bayes, Logistic Regression, and SVM
- Perform GridSearchCV Hyperparameter Tuning
- Save the final optimized Model & TF-IDF Vectorizer into `models/`

```bash
python -m src.train
```

### 2. Start the FastAPI Backend Application
Open a new terminal instance in the root project directory and start the FastAPI service:
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
*Tip: Interactive API docs can be tested directly at http://localhost:8000/docs*

### 3. Start the Streamlit Frontend UI
Open another terminal instance and run the web visualization layer:
```bash
streamlit run app/main.py
```
*The app is available by default at http://localhost:8501*

---

## Deployment Architectures

### Deploying the Backend on Render
1. Create a `render.yaml` specification or configure a deployment directly in the Render dashboard.
2. Link your repository, and create a **Web Service**.
3. **Configuration Details**:
   - Environment: `Python 3`
   - Build Command: 
     ```bash
     pip install -r requirements.txt && python -c "import nltk; [nltk.download(x) for x in ['stopwords', 'wordnet', 'punkt', 'punkt_tab']]"
     ```
   - Start Command:
     ```bash
     uvicorn api.main:app --host 0.0.0.0 --port $PORT
     ```

### Deploying the Frontend on Hugging Face Spaces
1. Go to Hugging Face Spaces, and initiate a new workspace natively using **Streamlit** SDK.
2. Upload `app/main.py` (consider renaming to `app.py` at the root for standard spaces config) and `requirements.txt`.
3. In your Streamlit code, securely update the `API_URL` variable to point to your live Render Backend Web Service endpoint instead of `localhost:8000`.
4. Hugging Face Spaces handles the native build & execution seamlessly!
