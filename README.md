# CyberBreach Analytics — Flask Web Application

A sunlight-orange themed, dual-module analytics platform for cyber security breach prediction and SEM analysis.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```
Open: http://localhost:5000

## Default Credentials
| Username | Password  | Role  |
|----------|-----------|-------|
| admin    | admin123  | Admin |
| user1    | user123   | User  |

## Admin Module
- **Model Training** — Upload `Cyber Security Breaches.csv`, trains LightGBM + Stacking Classifier (RF + SVM + GradientBoosting + LGB → Logistic Regression). Live training log with metrics dashboard.
- **User Management** — Create / delete platform users, assign roles.
- **SEM Analysis** — Upload dataset, generates 6 SEM charts (breach distribution, top states, individuals affected histogram, breaches over time, correlation heatmap, SEM path diagram).

## User Module
- **Predictions** — Upload test CSV (no target column required), choose model, view predicted breach type distribution chart + tabular results.
- **SEM Visualization** — Same 6-chart SEM analysis view available to end users.

## Expected CSV Columns (Training / Prediction)
```
Date_of_Breach, Name_of_Covered_Entity, State, Covered_Entity_Type,
Individuals_Affected, Type_of_Breach, Location_of_Breached_Information,
Business_Associate_Involved, Summary, year
```

## Project Structure
```
cyberbreach_app/
├── app.py               # Flask application
├── requirements.txt
├── models/              # Trained model files (auto-created)
├── uploads/             # Uploaded datasets (auto-created)
└── templates/
    ├── base.html
    ├── login.html
    ├── admin_dashboard.html
    ├── admin_train.html
    ├── admin_users.html
    ├── admin_sem.html
    ├── user_dashboard.html
    ├── user_predict.html
    └── user_sem.html
```
