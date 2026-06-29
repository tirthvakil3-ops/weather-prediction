# WeatherGuard AI ⛈️🤖

## AI-Powered Real-Time Weather Monitoring and Personalized Alert System Using Satellite Data from MOSDAC

**B.Tech CSE Research Project** | Built by **Tirth & Rahul**

---

## 🌟 Features

- **Real-Time Weather Data**: Fetches live weather data from Open-Meteo API (ERA5 Reanalysis)
- **AI Prediction Models**: Random Forest, Gradient Boosting, LSTM for temperature, rainfall, and severe weather prediction
- **Personalized Alerts**: IMD-standard color-coded alerts (Green/Yellow/Orange/Red) with location-based customization
- **Interactive Dashboard**: Dark-mode glassmorphism UI with charts, maps, and 7-day forecasts
- **10 Indian Cities**: Delhi, Mumbai, Bangalore, Chennai, Kolkata, Hyderabad, Ahmedabad, Pune, Jaipur, Lucknow
- **MOSDAC Integration**: Support for ISRO INSAT-3D/3DR satellite data processing

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the ML Pipeline (Downloads real data + trains models)
```bash
python run_pipeline.py
```

### 3. Start the Dashboard
```bash
python app/app.py
```

### 4. Open Browser
```
http://localhost:5000
```

---

## 📁 Project Structure

```
weather-ai-project/
├── data/                    # Data storage
│   ├── raw/kaggle/          # Downloaded real weather CSVs
│   ├── raw/mosdac/          # MOSDAC satellite HDF5 files
│   ├── processed/           # Cleaned, feature-engineered data
│   └── models/              # Trained ML models (.pkl) + plots
├── src/                     # Source modules
│   ├── data_loader.py       # Real data download (Open-Meteo API)
│   ├── preprocessor.py      # Data cleaning pipeline
│   ├── feature_engine.py    # Feature engineering
│   ├── model_trainer.py     # ML model training & evaluation
│   ├── predictor.py         # Production inference engine
│   └── alert_engine.py      # Personalized alert generation
├── app/                     # Flask web application
│   ├── app.py               # Flask main + API routes
│   ├── templates/           # HTML templates
│   └── static/              # CSS, JS, images
├── tests/                   # Unit tests
├── docs/                    # Research paper & diagrams
├── config.py                # Central configuration
├── run_pipeline.py          # Master pipeline runner
└── requirements.txt         # Python dependencies
```

---

## 🧠 ML Models

| Model | Task | Algorithm | Key Metric |
|-------|------|-----------|------------|
| Temperature Predictor | Predict max temp | Random Forest Regressor | R², MAE |
| Rainfall Predictor | Predict precipitation | Gradient Boosting Regressor | R², RMSE |
| Severity Classifier | Classify weather risk | Random Forest Classifier | Accuracy, F1 |

---

## 📊 Data Sources

- **Open-Meteo API**: Real ERA5 reanalysis data (free, no API key)
- **MOSDAC (ISRO)**: INSAT-3D/3DR satellite products (SST, Rainfall, Cloud Mask)

---

## 📄 Research Paper

Full IEEE-format research paper available in `docs/research_paper.docx`

---

## 🛡️ Alert System

Following IMD (India Meteorological Department) standards:
- 🟢 **Green**: No warning
- 🟡 **Yellow**: Watch - be updated
- 🟠 **Orange**: Alert - be prepared
- 🔴 **Red**: Warning - take action

---

## 📜 License

MIT License - Academic Research Use

## 🙏 Acknowledgments

- MOSDAC (ISRO) for satellite data infrastructure
- Open-Meteo for free weather API
- India Meteorological Department for alert standards
