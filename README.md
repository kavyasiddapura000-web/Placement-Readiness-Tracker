# AI-Based Web Application for Student Placement Readiness Tracking and Prediction

## Overview
A centralized placement preparation tracking, ML readiness prediction, and faculty cohort monitoring platform.

### Architecture & Component Mapping
| Component | Implementation |
| --- | --- |
| **ML Algorithm** | `RandomForestClassifier` (`scikit-learn`) |
| **Data Processing** | `pandas` DataFrames |
| **Model Training** | `scikit-learn` (`train_test_split`, `classification_report`, `joblib`) |
| **Weak-Area Detection** | Benchmark & cohort-relative performance analysis (`rule_engine.py`) |
| **Recommendations** | Deterministic Rule-Based Engine (`IF-THEN` rules in `rule_engine.py`) |
| **Data Storage** | `SQLite` (`placement.db` auto-created and seeded on first run) |
| **Visualisation** | `Chart.js` (`static/js/chart.umd.min.js`) |

> **Key Design Distinction:** Placement readiness classification (`Placement Ready`, `Moderate Prep`, `Needs Support`) uses the trained **Random Forest Classifier**, while personalized study suggestions use a deterministic **Rule-Based Recommendation Engine**—making the system transparent, testable, and easy to explain.

## Running in VS Code
1. Extract the zip file and open the extracted `placement-readiness-app` folder in **VS Code** (`File -> Open Folder...`).
2. Open the VS Code terminal (`Ctrl + ~`) and install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the application:
   - Press **F5** (uses `.vscode/launch.json`), **or**
   - Run in the VS Code terminal:
     ```powershell
     python app.py
     ```
4. Open your browser at:
   - **Student Dashboard:** `http://127.0.0.1:5050/`
   - **Faculty View:** `http://127.0.0.1:5050/faculty`
