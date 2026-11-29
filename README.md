# Isolation Forest-Based Anomaly Detection

## 1. Project Overview

This project implements an **Anomaly Detection System using the Isolation Forest Machine Learning Algorithm**.

The main objective is to identify unusual temperature readings in sensor data by distinguishing normal observations from anomalous observations.

The project uses two datasets:

- **Synthetic Sensor Dataset:** Generated temperature readings containing artificially introduced anomalies.
- **NAB Dataset:** Real-world ambient temperature data from the Numenta Anomaly Benchmark (NAB).

The Isolation Forest algorithm is applied to both datasets to detect unusual temperature patterns.

## 2. Objectives

- Generate synthetic sensor temperature data.
- Explore and visualize sensor readings.
- Identify actual anomalies in synthetic data.
- Implement the Isolation Forest algorithm.
- Detect anomalies in real-world temperature data.
- Compare actual and predicted anomalies.
- Evaluate model performance using classification metrics.
- Experiment with different contamination values.

## 3. Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## 4. Machine Learning Algorithm

### Isolation Forest

Isolation Forest is an unsupervised machine learning algorithm used for anomaly detection.

It identifies anomalies by isolating unusual observations from normal observations.

The algorithm works by randomly selecting features and split values to create isolation trees.

Anomalies are generally isolated using fewer splits than normal observations.

**Model Configuration:**

| Parameter | Value |
|---|---|
| Algorithm | Isolation Forest |
| Number of Estimators | 100 |
| Contamination | 0.05 |
| Random State | 42 |

The model returns:
- `1` – Normal observation
- `-1` – Anomalous observation

These predictions are converted into:
- `0` – Normal
- `1` – Anomaly

## 5. Datasets

### A. Synthetic Sensor Dataset

A synthetic dataset containing 1,000 temperature readings is generated using Python.

Dataset characteristics:
- 1,000 temperature observations.
- Temperature readings generated using a sine function and random noise.
- 50 artificially injected temperature anomalies.
- Timestamp information for each observation.

**Features:**
- `timestamp`
- `temperature`
- `actual_anomaly`

### B. NAB Real-World Dataset

The project also uses the Ambient Temperature System Failure dataset from the Numenta Anomaly Benchmark (NAB).

Dataset location:

`NAB/data/realKnownCause/ambient_temperature_system_failure.csv`

The actual anomaly windows are obtained from:

`NAB/labels/combined_windows.json`

These labelled anomaly windows are used to generate actual anomaly labels and evaluate the model's predictions.

## 6. Project Workflow

1. Import required Python libraries.
2. Generate synthetic sensor temperature data.
3. Explore and understand the dataset.
4. Visualize temperature readings and actual anomalies.
5. Prepare data for machine learning.
6. Train the Isolation Forest model.
7. Predict anomalies.
8. Visualize detected anomalies.
9. Evaluate model performance.
10. Experiment with different contamination values.
11. Load and explore the real-world NAB dataset.
12. Apply Isolation Forest to NAB temperature readings.
13. Compare predicted anomalies with NAB anomaly labels.
14. Generate a confusion matrix and classification report.

## 7. Project Structure

```text
Anomaly-Detection-ICA3/
│
├── NAB/
│   ├── data/
│   │   └── realKnownCause/
│   │       └── ambient_temperature_system_failure.csv
│   └── labels/
│       └── combined_windows.json
│
├── data/
│   └── synthetic_sensor_data.csv
│
├── notebooks/
│   └── Anomaly_Detection_Isolation_Forest.ipynb
│
├── results/
│   ├── Confusion_Matrix.png
│   ├── NAB_Dataset_Isolation_Forest_Results.png
│   ├── NAB_Real-World_Ambient_Temperature_Data.png
│   ├── actual_anomalies_sensor_temperature_readings.png
│   ├── anomaly_detection_predictions.csv
│   ├── detected_anomalies.png
│   ├── nab_confusion_matrix.png
│   └── sensor_temperature_readings.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/sahani02/2021ICT15_Anomaly-Detection_ICA3.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Anomaly-Detection-ICA3
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Open Jupyter Notebook

```bash
jupyter notebook
```

Open:

`notebooks/Anomaly_Detection_Isolation_Forest.ipynb`

Run the notebook cells sequentially.

**Important:** The NAB dataset must be available in the specified project directory for the real-world dataset experiments.

## 9. Model Evaluation

The model is evaluated using the following performance metrics:

- **Accuracy:** Measures the overall proportion of correct predictions.
- **Precision:** Measures how many predicted anomalies are actually anomalies.
- **Recall:** Measures how many actual anomalies are successfully detected.
- **F1-Score:** Represents the balance between precision and recall.
- **Confusion Matrix:** Shows correct and incorrect classifications.

The project also experiments with different contamination values:

- 0.02
- 0.05
- 0.10

## 10. Results and Visualizations

The project generates the following visualizations:

### Synthetic Sensor Data

- Sensor Temperature Readings

<img width="3456" height="1407" alt="sensor_temperature_readings" src="https://github.com/user-attachments/assets/98c02d66-b24d-429a-82e0-18d6c7535f79" />

  
- Actual Sensor Anomalies

<img width="3456" height="1407" alt="actual_anomalies_sensor_temperature_readings" src="https://github.com/user-attachments/assets/b1eb864c-acc3-473a-9a35-ccaf1ac71f1b" />


- Isolation Forest Detected Anomalies

<img width="3456" height="1638" alt="detected_anomalies" src="https://github.com/user-attachments/assets/477bb7f7-8ff8-41fa-917c-40781ea6121b" />


- Confusion Matrix

<img width="1620" height="1361" alt="Confusion_Matrix" src="https://github.com/user-attachments/assets/41bd55fa-0b09-4bb5-8535-3e8097d8de9a" />
  

### Real-World NAB Dataset

- Real-World Ambient Temperature Data

<img width="4144" height="1467" alt="NAB_Real-World_Ambient_Temperature_Data" src="https://github.com/user-attachments/assets/bfc86b21-459b-4fd8-a092-aa3ae4553d99" />

  
- NAB Dataset Isolation Forest Results

<img width="4144" height="1767" alt="NAB_Dataset_Isolation_Forest_Results" src="https://github.com/user-attachments/assets/de39d7cf-bb77-4c47-8d8e-badf1b7836a7" />

  
- NAB Dataset Confusion Matrix

<img width="1768" height="1407" alt="nab_confusion_matrix" src="https://github.com/user-attachments/assets/1356cd9d-cd16-4682-8d65-457398a4fabd" />


All generated visualizations and prediction results are saved in the `results/` directory.

## 11. Expected Outcome

The project demonstrates how the Isolation Forest algorithm can identify unusual temperature readings in both synthetic and real-world sensor datasets.

It also demonstrates how anomaly detection performance can be evaluated by comparing model predictions with actual anomaly labels.

## 12. Author

**Student Project – Data Science ICA 3**

**Student Registration Number – 2021/ICT/15**

**Project Title:** Isolation Forest-Based Anomaly Detection

**Course:** Data Science - EL4122

**Language:** Python

---

