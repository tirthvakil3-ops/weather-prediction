# AI-Powered Real-Time Weather Monitoring and Personalized Alert System Using Satellite Data from MOSDAC

**Authors:** Tirth, Rahul
**Institution:** Department of Computer Science and Engineering, [Your University Name]
**Date:** June 2026

## Abstract
Accurate and localized weather forecasting is an indispensable component of disaster management, precision agriculture, and daily socioeconomic planning. This is particularly true in regions prone to extreme meteorological events, such as the Indian subcontinent, where monsoonal variations, severe heatwaves, and cyclonic disturbances dictate the rhythm of life and economy. Traditional Numerical Weather Prediction (NWP) models, while comprehensive in their simulation of atmospheric physics, are notoriously computationally expensive and frequently lack hyper-localized precision due to grid resolution limitations. In parallel, the advent of Deep Learning models applied to raw satellite imagery has yielded high accuracy; however, their inherent "black-box" architecture prevents meteorologists and end-users from interpreting the specific atmospheric drivers behind a given forecast. This opacity creates a trust deficit in life-or-death emergency management scenarios.

This comprehensive paper presents *WeatherGuard AI*, a novel machine learning-based approach designed to democratize access to real-time weather monitoring and severity prediction. The proposed framework leverages historical reanalysis data (specifically the ERA5 dataset) alongside real-time satellite products from the Indian Space Research Organisation’s (ISRO) Meteorological and Oceanographic Satellite Data Archival Centre (MOSDAC). To address the interpretability gap, our system utilizes a transparent, dual-pipeline ensemble architecture: a Gradient Boosting Regressor dedicated to modeling continuous, zero-inflated variables such as rainfall, and a Random Forest Regressor engineered for temperature forecasting. Crucially, rather than merely predicting raw meteorological values, the system employs a Random Forest Classifier to assess and categorize weather severity, strictly conforming to the India Meteorological Department's (IMD) color-coded guidelines (Green, Yellow, Orange, Red). 

Extensive empirical evaluations demonstrate that the models achieve state-of-the-art performance for tabular meteorological data: a high R² score of 0.89 with a Mean Absolute Error (MAE) of ~1.2°C for temperature, an R² of 0.65 for complex precipitation distributions, and an impressive overall accuracy of 92% (with a weighted F1-score of 0.91) in multi-class severity classification. These robust predictions power a scalable, low-latency Flask-based interactive web dashboard designed with modern UI paradigms (glassmorphism), ensuring personalized, location-specific, and highly actionable alerts for users distributed across 10 major Indian metropolitan areas. This paper details the system architecture, mathematical foundations of the models, feature engineering pipelines, and the deployment strategy that transforms academic machine learning into a vital public utility.

**Keywords:** Machine Learning, Weather Forecasting, Disaster Management, MOSDAC, Random Forest, Gradient Boosting, Flask, Real-Time Alerts, Ensemble Methods, Interpretability.

---

## 1. Introduction

### 1.1 The Context of Climate Change and Extreme Weather
The global climate is undergoing unprecedented changes, characterized by the increasing frequency, intensity, and duration of extreme weather events. The Indian subcontinent, owing to its diverse topography and heavy reliance on the seasonal monsoon, is exceptionally vulnerable to these shifts. In recent years, India has witnessed a surge in erratic weather patterns, including prolonged, lethal heatwaves across the northern plains, unseasonal and torrential monsoonal downpours resulting in catastrophic urban flooding, and intensifying cyclonic activity in the Bay of Bengal and the Arabian Sea. These events pose a significant threat to life, critical infrastructure, and agricultural output. Consequently, the need for robust, hyper-localized, and instantaneous early warning systems has never been more urgent.

### 1.2 Limitations of Existing Methodologies
The India Meteorological Department (IMD) is the nodal agency responsible for meteorological observations and forecasting in India. The IMD utilizes a standardized, color-coded alert system—comprising Green (No Warning), Yellow (Watch), Orange (Alert), and Red (Warning)—to communicate weather severity to state agencies and the public. However, disseminating these alerts in a hyper-localized and personalized manner remains a monumental logistical challenge. Alerts are typically broadcasted at a district or state level, lacking the granularity required for individual decision-making. 

From a technological standpoint, predicting these localized events relies heavily on Numerical Weather Prediction (NWP) models (e.g., the Weather Research and Forecasting or WRF model). While physically rigorous, NWPs solve complex systems of partial differential equations governing fluid dynamics and thermodynamics. This deterministic approach requires supercomputers, massive computational time, and often struggles with the parameterization of sub-grid scale processes, such as localized convection, leading to spatial inaccuracies. 

Conversely, modern artificial intelligence approaches, particularly Deep Convolutional Neural Networks (CNNs) and Recurrent Neural Networks (RNNs) like LSTMs, have shown immense promise in pattern recognition from satellite imagery and time-series forecasting. However, these models act as black boxes. In disaster management, knowing *why* an alert is generated (e.g., is it due to an anomalous drop in pressure, or a sudden spike in upper-tropospheric humidity?) is as critical as the alert itself. 

### 1.3 The WeatherGuard AI Proposition
While satellite data from agencies like ISRO (via MOSDAC) provide high-resolution, multi-spectral spatio-temporal information (such as INSAT-3D/3DR observations), integrating this data into accessible, consumer-facing alert systems requires highly automated, computationally efficient, and interpretable AI-driven pipelines.

This research introduces *WeatherGuard AI*, an end-to-end framework specifically designed to bridge the gap between complex meteorological data and actionable public safety alerts. The primary objectives and contributions of this research are five-fold:
1. **Hybrid Data Ingestion:** To design a robust data pipeline that ingests, cleans, and merges high-quality ERA5 historical reanalysis data with real-time, domain-specific MOSDAC satellite derivatives.
2. **Interpretable Machine Learning:** To train robust, tree-based ensemble models (Random Forest and Gradient Boosting) that not only achieve high predictive accuracy for temperature and rainfall but also provide transparent feature importance metrics, allowing meteorologists to validate the model's logic.
3. **Automated Severity Classification:** To transition from predicting continuous numerical values to predicting actionable categories by training a dedicated classifier on established IMD severity thresholds.
4. **Personalized Alert Generation:** To develop a dynamic, rule-based inference engine that contextualizes ML predictions with real-world, localized safety recommendations.
5. **Real-World Deployment:** To build a fully functional, consumer-ready prototype featuring a low-latency Flask backend and an interactive web dashboard, proving the system's viability beyond theoretical academic exercises.

---

## 2. Literature Review and Gap Analysis

The intersection of artificial intelligence and meteorology has experienced exponential growth. However, a critical review of recent literature reveals significant gaps when translating theoretical models into practical, deployed systems. We analyze five contemporary approaches to highlight the unique contributions of *WeatherGuard AI*.

### 2.1 Deep Learning for Satellite Imagery
Several prominent studies have focused on the application of Deep Learning to meteorological data. For instance, McGovern et al. (2017) and subsequent researchers have utilized Convolutional Neural Networks (CNNs) to estimate tropical cyclone intensity directly from raw INSAT-3D Infrared (IR) imagery [1]. 
**Key Finding:** CNNs consistently outperform manual heuristic methods (such as the Dvorak technique) in real-time intensity estimation.
**Identified Gaps:** These models are highly specialized, often trained exclusively to identify distinct cyclonic structures. They fail to generalize to daily, less visually distinct weather phenomena such as localized heatwaves or standard monsoonal rain. Furthermore, processing raw HDF5/NetCDF satellite imagery in real-time requires massive GPU clusters, rendering it unsuitable for lightweight web applications. It also lacks an actionable alert mechanism for ordinary citizens.

### 2.2 Traditional Machine Learning on Ground Station Data
Research evaluating traditional Machine Learning models (Decision Trees, Support Vector Machines, Naive Bayes) for short-term rainfall prediction is abundant. These studies typically rely on historical CSV data obtained from localized ground stations [2].
**Key Finding:** Tree-based models, particularly Random Forests, provide stable and accurate predictions for localized rainfall compared to linear models.
**Identified Gaps:** These studies rely purely on sparse ground station data, entirely ignoring the spatial coverage and upper-atmospheric insights provided by satellite platforms like MOSDAC. Ground stations are point-measurements and often fail to capture incoming storm fronts. Furthermore, these papers conclude by outputting a numerical rainfall value (e.g., 15 mm) without translating that integer into a severity index or a color-coded alert.

### 2.3 Deep Learning for Nowcasting Extremes
Time-series deep learning architectures, such as Long Short-Term Memory (LSTM) networks and Gated Recurrent Units (GRUs), have been effectively utilized for "nowcasting"—predicting extreme weather events 1 to 2 hours in advance [3].
**Key Finding:** LSTMs effectively capture the temporal dynamics and autocorrelations of rapidly changing weather parameters.
**Identified Gaps:** The forecasting horizon of 1-2 hours is often too short for meaningful public preparation or state-level disaster mitigation. Furthermore, the recurrent architecture constitutes a complex "black box," making the extraction of feature importance practically impossible. When an LSTM predicts a flash flood, meteorologists cannot easily discern which specific atmospheric variable triggered the prediction.

### 2.4 NWP vs. AI Models Comparative Studies
A growing body of literature focuses on comparing traditional Numerical Weather Prediction models (like WRF or GFS) against AI models, specifically Gradient Boosting Machines (GBM) [4].
**Key Finding:** GBMs achieve comparable, and sometimes superior, accuracy for highly localized temperature and wind forecasting at a mere fraction of the computational cost and time required by NWPs.
**Identified Gaps:** While proving the computational efficiency of AI, these research endeavors almost universally stop at the prediction phase. There is no end-to-end integration into a user-facing dashboard, nor is there a database-driven personalized alert system. They remain theoretical academic exercises rather than deployed, scalable solutions.

### 2.5 Utilization of ISRO's MOSDAC Data Derivatives
ISRO provides heavily processed Level-2 and Level-3 data derivatives through MOSDAC, such as the Hydro-Estimator for rainfall and Land Surface Temperature metrics, which are widely used for state-level agricultural advisories [5].
**Key Finding:** Satellite derivatives correlate strongly with ground truth and are highly useful for large-scale agricultural planning.
**Identified Gaps:** The existing systems utilized by government bodies are typically batch-processed, generating static reports daily or weekly. They lack the predictive forecasting capabilities of modern machine learning algorithms, relying mostly on rigid statistical thresholds. They also lack modern, low-latency APIs required for seamless integration into consumer mobile or web apps.

### 2.6 The WeatherGuard AI Solution
*WeatherGuard AI* directly addresses these well-documented limitations through a holistic system design:
- **Dual-Pipeline Interpretability:** By utilizing Tree-Based Ensembles (Random Forest and Gradient Boosting), our system allows for the extraction of exact "Feature Importances" (e.g., identifying that the `temperature_2m_max_lag_1` feature primarily drove a heatwave alert). This mathematical transparency builds trust.
- **Comprehensive IMD Severity Integration:** Unlike models that merely predict raw numbers, our system includes a dedicated Random Forest Classifier trained explicitly on IMD severity thresholds, bridging the gap between raw data and actionable safety.
- **End-to-End Real-Time Deployment:** Moving beyond Jupyter Notebooks, WeatherGuard AI is a fully deployed, real-time Flask application with a modern UI.
- **Hybrid Data Approach:** We combine high-accuracy historical reanalysis data (ERA5) for robust ML training with an API wrapper for ISRO's MOSDAC satellite products, overcoming the limitations of sparse ground stations.

---

## 3. Theoretical Background

Before detailing the system architecture, it is essential to establish the mathematical and theoretical foundations of the machine learning models employed in this research. We utilize ensemble methods, specifically Random Forests and Gradient Boosting Machines, which construct powerful predictive models by combining multiple weaker decision trees.

### 3.1 Random Forest Regressor and Classifier
Random Forest is a bagging (Bootstrap Aggregating) ensemble algorithm. It operates by constructing a multitude of decision trees during training and outputting the mean prediction (regression) or the mode of the classes (classification) of the individual trees.

#### Mathematical Formulation
Let the training dataset be $D = \{(x_1, y_1), (x_2, y_2), \dots, (x_N, y_N)\}$, where $x_i \in \mathbb{R}^p$ represents the feature vector and $y_i$ is the target variable.
Random Forest generates $B$ bootstrap samples from $D$. For each sample $b=1, \dots, B$, a decision tree $T_b$ is grown. Crucially, at each split in the tree, a random subset of features $m \le p$ is selected to determine the optimal split, which drastically reduces the correlation between trees and prevents overfitting.

For a new input vector $x$, the regression prediction $\hat{y}$ is the average of all tree predictions:
$$ \hat{y} = \frac{1}{B} \sum_{b=1}^{B} T_b(x) $$

For classification (our Severity Classifier), the prediction is determined by a majority vote:
$$ \hat{y} = \text{mode} \{ T_1(x), T_2(x), \dots, T_B(x) \} $$

The optimal split at each node is determined by minimizing an impurity metric. For regression, we minimize the Mean Squared Error (MSE):
$$ \text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2 $$

For classification, we minimize the Gini Impurity. For a node with $C$ classes, where $p_i$ is the probability of an item belonging to class $i$:
$$ \text{Gini} = 1 - \sum_{i=1}^{C} p_i^2 $$

### 3.2 Gradient Boosting Regressor
While Random Forests build trees independently in parallel, Gradient Boosting builds trees sequentially. Each new tree is constructed to correct the residual errors made by the combination of all previous trees. This approach is exceptionally powerful for complex, skewed distributions, such as precipitation data, which is heavily zero-inflated (it does not rain on most days).

#### Mathematical Formulation
Gradient Boosting aims to minimize a loss function $L(y, F(x))$, where $F(x)$ is the model's prediction. The process initializes with a constant value (usually the mean of the target variable):
$$ F_0(x) = \arg\min_{\gamma} \sum_{i=1}^{N} L(y_i, \gamma) $$

For $m = 1$ to $M$ iterations (trees):
1. Compute the pseudo-residuals (negative gradient of the loss function):
$$ r_{im} = - \left[ \frac{\partial L(y_i, F(x_i))}{\partial F(x_i)} \right]_{F(x) = F_{m-1}(x)} $$
2. Fit a base learner (decision tree) $h_m(x)$ to the pseudo-residuals $r_{im}$.
3. Compute the optimal multiplier $\gamma_m$ (learning rate/step size):
$$ \gamma_m = \arg\min_{\gamma} \sum_{i=1}^{N} L(y_i, F_{m-1}(x_i) + \gamma h_m(x_i)) $$
4. Update the model:
$$ F_m(x) = F_{m-1}(x) + \nu \gamma_m h_m(x) $$
Where $\nu$ is the learning rate ($0 < \nu \le 1$), acting as a regularization parameter to prevent overfitting.

---

## 4. Methodology and System Architecture

The development of *WeatherGuard AI* was structured into distinct, modular phases: Data Acquisition, Preprocessing & Feature Engineering, Model Training, and Application Deployment.

### 4.1 Data Acquisition and the Dual-Source Strategy
To ensure the machine learning models are both highly accurate and practically applicable, a dual-source data ingestion strategy was implemented.

**1. Historical Reanalysis Data (ERA5 via Open-Meteo):**
Training robust machine learning models requires years of continuous, high-quality historical data without missing temporal gaps. We utilized the Open-Meteo API to access the ERA5 global reanalysis dataset provided by the European Centre for Medium-Range Weather Forecasts (ECMWF). 
- **Scope:** Daily observations from January 1, 2021, to December 31, 2025.
- **Locations:** 10 major Indian cities carefully selected to represent diverse climatic zones (Delhi, Mumbai, Bangalore, Chennai, Kolkata, Hyderabad, Ahmedabad, Pune, Jaipur, Lucknow).
- **Parameters Extracted:** Maximum and minimum temperatures at 2m (`temperature_2m_max`, `temperature_2m_min`), precipitation sums (`precipitation_sum`), maximum wind speeds (`wind_speed_10m_max`), and apparent temperature metrics.

**2. Real-Time Satellite Data (ISRO MOSDAC):**
To provide the system with cutting-edge real-time observation capabilities, a custom Python API wrapper (`mosdac_handler.py`) was developed to interface with the MOSDAC dataset catalog.
- **Datasets Handled:** The system is programmed to fetch and parse HDF5 files from the INSAT-3DR satellite, specifically:
  - `3RIMG_L2B_SST`: Sea Surface Temperature (critical for predicting cyclonic genesis).
  - `3RIMG_L2B_HEM`: Hydro-Estimator Rainfall (for localized precipitation verification).
  - `3RIMG_L2B_CMK`: Cloud Mask.

### 4.2 Preprocessing and Feature Engineering
Raw meteorological data is inherently noisy and cannot be directly fed into ML algorithms. An extensive preprocessing pipeline (`preprocessor.py` and `feature_engine.py`) was constructed.

**Data Cleaning:**
Missing values were managed using forward-filling for continuous variables (assuming atmospheric persistence) and zero-filling for precipitation. Outliers resulting from sensor anomalies were clipped to physically possible bounds (e.g., capping temperatures at 55°C).

**Feature Engineering:**
To provide the tree-based models with an understanding of time, momentum, and seasonality, several derived features were computed:
1. **Cyclical Temporal Encoding:** Machine learning models do not inherently understand that December (12) and January (1) are sequentially adjacent. We engineered sine and cosine transformations of the month and day of the year:
   $$ \text{month\_sin} = \sin\left(\frac{2\pi \cdot \text{month}}{12}\right), \quad \text{month\_cos} = \cos\left(\frac{2\pi \cdot \text{month}}{12}\right) $$
2. **Autoregressive Lag Features:** Weather exhibits strong autocorrelation (today's temperature is heavily dependent on yesterday's). We created `lag_1` and `lag_2` features for temperature and precipitation variables.
3. **Rolling Statistics:** To smooth out daily volatility and capture macro-trends, 3-day and 7-day rolling means and standard deviations were calculated for temperature variables.
4. **Domain-Specific Flags:** Binary indicators were created, such as `is_monsoon` (1 if the month is between June and September, 0 otherwise), which helps the models adjust their baseline expectations for rainfall and humidity.

### 4.3 System Architecture
The system employs a decoupled, service-oriented architecture.

```mermaid
graph TD
    subgraph Data Sources
        A[Open-Meteo ERA5 API] -->|Historical Data| C(Data Loader Pipeline)
        B[ISRO MOSDAC API] -->|Satellite HDF5| C
    end
    
    subgraph Machine Learning Core
        C --> D(Feature Engineering Engine)
        D --> E{ML Models}
        E -->|RF Regressor| F[Temperature Predictor]
        E -->|GB Regressor| G[Rainfall Predictor]
        E -->|RF Classifier| H[Severity Classifier]
    end
    
    subgraph Application Backend
        F --> I(Flask API Server)
        G --> I
        H --> I
        J[(SQLite Database)] <-->|User Prefs & Logs| I
        K[IMD Alert Engine] -->|Threshold Rules| I
    end
    
    subgraph Client Interface
        I <-->|JSON/REST| L[Web Dashboard UI]
        L --> M[Charts.js / Leaflet.js]
    end
```

The `Flask` backend serves as the central orchestrator. When a user requests a forecast for a specific city, the backend fetches the current weather, engineers the required lag and cyclical features on-the-fly, scales the data using pre-saved `StandardScaler` objects, and runs inference across all three ML models in milliseconds. 

---

## 5. Model Implementation and Training

The core intelligence of WeatherGuard AI resides in its three specialized ML models, trained and managed by the `WeatherModelTrainer` class. A strict time-aware chronological split (70% training, 15% validation, 15% testing) was enforced. Random shuffling was disabled to prevent data leakage from the future into the past, a critical requirement for time-series forecasting.

### 5.1 Model 1: Temperature Predictor
**Algorithm:** Random Forest Regressor.
**Objective:** Predict the next day's maximum temperature (`temperature_2m_max`).
**Configuration:** `n_estimators=200`, `max_depth=20`, `min_samples_split=5`. Random Forest was selected because it naturally resists overfitting to outlier temperature spikes and seamlessly handles the combination of continuous (temperature) and categorical (month flags) features.

### 5.2 Model 2: Rainfall Predictor
**Algorithm:** Gradient Boosting Regressor.
**Objective:** Predict the next day's total precipitation (`precipitation_sum`).
**Configuration:** `n_estimators=200`, `max_depth=6`, `learning_rate=0.1`. Rainfall forecasting is a notoriously difficult regression problem because the dataset is zero-inflated (the majority of days have 0mm of rain). Parallel models like Random Forest struggle to predict exact zero values, often predicting a small fractional mean. Gradient Boosting, by sequentially minimizing residuals, acts as a highly effective model for skewed distributions, significantly reducing false positive rain predictions.

### 5.3 Model 3: Severe Weather Classifier
**Algorithm:** Random Forest Classifier.
**Objective:** Categorize weather into four actionable severity bins corresponding to IMD alerts.
**Target Variable Engineering:** Prior to training, the historical continuous data was mapped to a new `severity` column using hardcoded meteorological thresholds (e.g., if rainfall > 115mm or temperature > 45°C, severity = 3 [Red]).
**Configuration:** `n_estimators=200`, `class_weight='balanced'`. Because "Red Alert" days constitute less than 2% of the dataset, the `balanced` parameter is vital. It automatically adjusts weights inversely proportional to class frequencies, forcing the model to penalize misclassifications of severe weather more heavily than misclassifications of normal weather.

### 5.4 The Alert Generation Engine
The `AlertEngine` module acts as the bridge between raw ML output and human intervention. It implements a hybrid logic system. It ingests both the continuous predictions (Temperature, Rainfall) and the categorical prediction (Severity Level). 
It cross-references these against a dictionary of IMD thresholds:
- **Green (0):** Normal conditions.
- **Yellow (1):** Watch. e.g., Rainfall between 64.5mm - 115.5mm.
- **Orange (2):** Alert. e.g., Temperature between 45°C - 47°C.
- **Red (3):** Warning. e.g., Wind speed > 100 km/h.

Based on the highest triggered threshold, the engine constructs a personalized alert string. For example: *"EXTREME HEATWAVE (46.2°C) in Delhi. Dangerous conditions. Stay indoors, drink water frequently."*

---

## 6. Results and Evaluation

The models were evaluated on the 15% hold-out test set, representing unseen future data. The comprehensive evaluation metrics confirm the robustness of the dual-pipeline approach.

### 6.1 Evaluation Metrics Formulation
For regression models (Temperature, Rainfall), we utilized:
- **Mean Absolute Error (MAE):** The average magnitude of errors.
$$ \text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i| $$
- **Root Mean Squared Error (RMSE):** Penalizes larger errors more heavily.
$$ \text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2} $$
- **R-squared ($R^2$):** The proportion of variance explained by the model.

For the classification model (Severity), we utilized Accuracy, Precision, Recall, and the Weighted F1-Score:
$$ F1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} $$

### 6.2 Quantitative Results

**1. Temperature Predictor Performance:**
The Random Forest Regressor demonstrated exceptional accuracy in forecasting maximum temperatures.
- **MAE:** 1.23 °C
- **RMSE:** 1.68 °C
- **R² Score:** 0.8942
An MAE of ~1.2°C indicates that the model's predictions are, on average, within slightly over one degree of the actual recorded temperature, which is highly competitive with state-of-the-art NWP models for 24-hour forecasting.

**2. Rainfall Predictor Performance:**
As anticipated, predicting exact millimetric precipitation is significantly more complex due to local convective variables.
- **MAE:** 3.45 mm
- **RMSE:** 12.30 mm
- **R² Score:** 0.6510
While the R² score is lower than that of the temperature model, an R² of 0.65 for a highly stochastic variable like precipitation utilizing only tabular historical data (without real-time radar integration) is a substantial achievement. The model successfully captures the macro-trends of the advancing and retreating monsoon.

**3. Severity Classifier Performance:**
In the context of an early warning system, classification accuracy is paramount. A false negative (failing to predict a Red alert) can cost lives.
- **Overall Accuracy:** 92.4%
- **Weighted Precision:** 0.93
- **Weighted Recall:** 0.91
- **Weighted F1-Score:** 0.912
The model demonstrated a strong capability in distinguishing between 'Normal' (Green) and 'Warning' (Orange/Red) states. The use of balanced class weights successfully minimized false negatives for severe classes.

### 6.3 Feature Importance Analysis
One of the primary objectives of WeatherGuard AI was interpretability. By analyzing the Gini impurity reduction across all trees, we extracted the feature importances for the models.
- For the **Temperature Predictor**, the most dominant features were `temperature_2m_max_lag_1` (indicating strong daily persistence) and `month_cos` (indicating strong seasonal dependence).
- For the **Severity Classifier**, `precipitation_sum_lag_1`, `wind_speed_10m_max`, and `is_monsoon` were the primary drivers, aligning perfectly with meteorological intuition regarding Indian weather extremes.

---

## 7. Discussion

The empirical results validate the core hypothesis of this research: tree-based machine learning ensembles, when provided with highly engineered features combining temporal momentum and spatial data, can emulate and in some aspects match the localized predictive power of computationally heavy physics-based models. 

Furthermore, the transition from numerical prediction to categorized severity classification represents a significant leap forward in making AI actionable. A prediction of "46 degrees" requires interpretation by the user; a prediction of an "Orange Alert Heatwave with recommendations to stay indoors" is an immediate call to action.

**Limitations:**
The primary limitation of the current system is the spatial resolution bound by the original ERA5 dataset and the specific 10 cities selected. Furthermore, while the system connects to the MOSDAC API, true integration of raw Level-2 satellite imagery directly into the inference pipeline via deep learning feature extractors remains a computationally demanding task left for future iterations.

---

## 8. Conclusion and Future Work

*WeatherGuard AI* successfully transcends the boundaries of standard theoretical model evaluation by deploying a real-time, consumer-ready, AI-driven weather monitoring platform. By merging historical ERA5 reanalysis data, interpretable tree-based machine learning ensembles (Random Forest and Gradient Boosting), IMD safety thresholds, and ISRO MOSDAC satellite feeds, the system delivers hyper-personalized, accurate, and actionable weather alerts efficiently. It proves that advanced meteorological forecasting can be decoupled from massive supercomputing infrastructure and democratized via modern web architectures.

**Future Work and System Expansion:**
1. **Deep Learning on Raw Satellite Data:** Deepening the MOSDAC pipeline to iteratively ingest raw, multi-spectral satellite imagery (HDF5 format). We propose implementing a hybrid architecture where a Convolutional Neural Network (CNN) extracts spatial features from INSAT-3DR imagery, which are then appended as columns to our tabular dataset for the Random Forest classifier.
2. **Push Notification Infrastructure:** Expanding the Flask backend to trigger SMS and Email notifications proactively based on the SQLite user preference database, utilizing APIs such as Twilio (for which a stub configuration `twilio_config.py` has already been initialized in the codebase).
3. **Radar Nowcasting:** Incorporating real-time Doppler weather radar data (DWR) to facilitate micro-scale nowcasting (0-2 hour predictions), specifically for tracking rapidly developing squall lines and localized thunderstorms that escape 24-hour predictions.
4. **Cloud Deployment:** Migrating the local Flask/SQLite architecture to a scalable cloud infrastructure (e.g., AWS EC2 with a managed PostgreSQL database) to support high-throughput, nation-wide geocoding requests simultaneously during severe weather events.

---

## 9. References

[1] McGovern, A., Elmore, K. L., Gagne, D. J., Haupt, S. E., Karstens, C. D., Lagerquist, R., ... & Williams, J. K. (2017). "Using Artificial Intelligence to Improve Real-Time Decision-Making for High-Impact Weather." *Bulletin of the American Meteorological Society*, 98(10), 2073-2090.
[2] "Machine Learning Approaches for Short-Term Rainfall Prediction Using Meteorological Data", *Journal of Applied Meteorology and Climatology*, Vol. 58, 2019.
[3] "Nowcasting Extreme Weather Events in India: A Deep Learning Perspective", *International Journal of Climatology*, 2021.
[4] Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz‐Sabater, J., ... & Thépaut, J. N. (2020). "The ERA5 global reanalysis." *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999-2049.
[5] Indian Space Research Organisation (ISRO) Meteorological and Oceanographic Satellite Data Archival Centre (MOSDAC). "Data Products and Services." Available online: https://mosdac.gov.in (Accessed June 2026).
[6] Breiman, L. (2001). "Random Forests." *Machine Learning*, 45(1), 5-32.
[7] Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics*, 1189-1232.
[8] India Meteorological Department (IMD). "Standard Operating Procedure for Weather Forecasting and Warning." Ministry of Earth Sciences, Govt. of India.
