# 📊 DataChat — AutoML Agent

> Upload any CSV, auto-preprocess your data, train and compare machine learning models, run live predictions, and ask questions about your data in plain English — all in one place.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/Powered%20by-Groq-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

**DataChat** is a no-code AutoML and AI analysis agent built with Streamlit. It is designed for data analysts, business users, and ML practitioners who want rapid insights and model training without writing any code. Simply upload a CSV file and DataChat handles everything — from data cleaning and feature encoding to model selection and conversational Q&A powered by **LLaMA 3.3 70B** via the Groq API.

---

## Features

- **Instant Data Health Report** — Summaries of row/column counts, missing values, duplicate records, and per-column statistics on upload.
- **Automated Preprocessing** — Handles missing value imputation (median for numerical, mode for categorical), label encoding, high-cardinality feature pruning, and standard scaling in a single click.
- **AutoML Model Training** — Automatically detects whether the task is classification or regression, then trains and benchmarks three models side-by-side:
  - *Classification:* Logistic Regression, Random Forest, Gradient Boosting
  - *Regression:* Linear Regression, Random Forest, Gradient Boosting
- **Live Prediction Form** — An interactive form pre-populated with feature means lets you adjust values and get instant predictions with confidence scores from the best-performing model.
- **Batch Prediction Export** — Run the best model over the full dataset and download results as a timestamped CSV.
- **AI-Powered Chat ("Ask Your Data")** — A conversational interface backed by LLaMA 3.3 70B (via Groq) that answers natural language questions about your dataset, model performance, and feature importance, and auto-generates Plotly charts when a visual would be helpful.
- **Full Report Export** — Download a plain-text report containing AutoML results and the full conversation history.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend / UI | Streamlit |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | scikit-learn |
| Visualizations | Plotly Express & Graph Objects |
| LLM / AI Chat | Groq API — `llama-3.3-70b-versatile` |
| Environment Config | python-dotenv |
| Statistical Utilities | statsmodels |

---

## Getting Started

### Prerequisites

- Python 3.9 or higher
- A [Groq API key](https://console.groq.com/) (free tier available)

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/datachat-automl.git
   cd datachat-automl
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your environment**

   Create a `.env` file in the project root:

   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **Run the app**

   ```bash
   streamlit run app.py
   ```

   The app will open at `http://localhost:8501` in your browser.

---

## Usage

1. **Upload a CSV file** using the file uploader (up to 200 MB; comma, tab, or pipe-separated formats supported).
2. **Review the data health report** — inspect shape, missing values, duplicates, and column distributions.
3. **Click "Auto Preprocess"** to clean and encode the data automatically.
4. **Select a target column** and click **"Train Models"** to benchmark three algorithms.
5. **Use the Live Prediction form** to test the best model interactively, or export batch predictions for the full dataset.
6. **Ask questions** in the chat panel — e.g., *"Which feature has the strongest correlation with the target?"* or *"Show me a bar chart of sales by region."*
7. **Download the full report** containing model scores and your conversation history.

---

## Project Structure

```
datachat-automl/
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .env                 # Environment variables (not committed)
├── .gitignore
└── README.md
```

---

## Configuration

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key for LLM-powered chat responses |

---

## Requirements

```
streamlit
pandas
plotly
groq
python-dotenv
statsmodels
scikit-learn
numpy
```

> **Note:** `scikit-learn` and `numpy` are used in the application but are not explicitly listed in `requirements.txt`. It is recommended to add them to avoid dependency resolution issues in fresh environments.

---

## Contributing

Contributions, issues, and feature requests are welcome. Please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature-name`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature-name`)
5. Open a Pull Request

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgements

- [Groq](https://groq.com/) for ultra-fast LLM inference
- [Meta AI](https://ai.meta.com/) for the LLaMA 3.3 model
- [Streamlit](https://streamlit.io/) for the rapid app framework
- [scikit-learn](https://scikit-learn.org/) for the ML utilities
