<strong> **DO NOT DISTRIBUTE OR PUBLICLY POST SOLUTIONS TO THESE LABS. MAKE ALL FORKS OF THIS REPOSITORY WITH SOLUTION CODE PRIVATE. PLEASE REFER TO THE STUDENT CODE OF CONDUCT AND ETHICAL EXPECTATIONS FOR COLLEGE OF INFORMATION TECHNOLOGY STUDENTS FOR SPECIFICS. ** </strong>

# WESTERN GOVERNORS UNIVERSITY

## D683 – ADVANCED AI AND ML

Welcome to Advanced AI and ML!

For specific task instructions and requirements for this assessment, please refer to the course page.
# 🏥 Clinical Predictive Readmission Engine (WGU Advanced AI/ML Topic Submission)

This advanced artificial intelligence and machine learning application utilizes a hyperparameter-optimized Random Forest Classifier to identify high-risk diabetic patients and predict potential 30-day clinical hospital readmissions. This system addresses an critical organizational need to lower preventable penalties and optimize clinical discharge workflows.

---

## 💻 1. System Engineering Infrastructure Requirements

To run this application reliably and reproduce the documented evaluation metrics, your computational environment must meet or exceed the following structural baseline configurations:

### Hardware Resource Allocations
* **Processor Architecture (CPU):** Minimum 8-Core Apple Silicon M-Series, Intel Core i7, or AMD Ryzen 7 equivalent processing unit.
* **System RAM Capacity:** 16 Gigabytes (GB) system memory workspace capacity minimum.
* **Disk Space Allocation:** 2.5 Gigabytes (GB) minimum available Solid-State Storage (SSD) for data dependencies and localized runtime compilation.

### Software Ecosystem Requirements
* **Runtime Base Engine:** Python 3.11.x (Optimized for Python 3.11.5)
* **IDE Platform Support:** Visual Studio Code (v1.94+) or Cloud Academy Sandbox Linux Terminal Workspace
* **Programmatic Dependency Library Specifications:**
  * `pandas==2.1.1`
  * `numpy==1.26.0`
  * `scikit-learn==1.3.1`

---

## 🚀 2. Sequential Execution & Deployment Playbook

Open your workspace command-line terminal interface inside your local IDE or the Cloud Academy Sandbox environment and execute the following command blocks in order to configure the environment, run data preprocessing, and execute model training.

### Step A: Project Folder Realignment & Virtual Environment Initialization
```bash
# 1. Step into the root repository directory path
cd /workspace/predictive-hospital-readmission

# 2. Establish an isolated Python virtual environment layer
python3.11 -m venv venv

# 3. Activate the runtime sandbox environment layer
source venv/bin/activate
```

### Step B: Core Package Dependency Ingestion
```bash
# 4. Upgrade the internal pip manager tools
pip install --upgrade pip

# 5. Download the exact required library versions
pip install pandas==2.1.1 numpy==1.26.0 scikit-learn==1.3.1
```

### Step C: Execute Data Preprocessing & Pipeline Transformations
```bash
# 6. Trigger data parsing, drop sparse parameters, and output scaled arrays
python src/preprocess.py
```
*Expected Terminal Output:* `[PREPROCESS] Complete. Preprocessed output successfully written to: data/processed_diabetic_data.csv`

### Step D: Execute Model Training, Cross-Validation, and Tuning
```bash
# 7. Run the primary predictive model architecture, evaluation reporting, and grid-search tuning
python src/model_pipeline.py
```
*Expected Terminal Output:* Logs detailing out-of-sample precision, recall, and F1-score bounds, followed by the optimized grid coordinates (e.g., `{'max_depth': 20, 'min_samples_split': 5, 'n_estimators': 200}`).

---

## 📂 3. Project Architecture View

