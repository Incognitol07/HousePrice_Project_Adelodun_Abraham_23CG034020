# House Price Prediction System

## Project Overview

This project is a Machine Learning-based web application that predicts house prices based on property features. It uses the **Ames Housing Dataset** and a **Random Forest Regressor** model. The system is served via a **Flask** web interface with a modern **Sidebar Layout** design.

## Features

- **Machine Learning Model**: Random Forest Regressor.
- **Input Features**:
  - Overall Quality (1-10)
  - Living Area (sq ft)
  - Basement Area (sq ft)
  - Garage Cars
  - Full Bathrooms
  - Year Built
- **Web GUI**: Premium glassmorphism design with a persistent sidebar.
- **Backend**: Python (Flask).

## Project Structure

```
HousePrice_Project_Adelodun_Abraham_23CG034020/
│
├── app.py                      # Flask Application
├── requirements.txt            # Python Dependencies
├── HousePrice_hosted_webGUI_link.txt # Submission Details
├── README.md                   # Project Documentation
│
├── model/                      # ML Model Directory
│   ├── model_building.py       # Training Script
│   └── house_price_model.pkl   # Trained Model
│
├── static/                     # Assets
│   ├── style.css               # Styling
│   └── fluent_bg.svg           # Background
│
└── templates/                  # HTML Templates
    └── index.html              # Frontend
```

## Setup & Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Train Model (Optional)**:
   ```bash
   python model/model_building.py
   ```
3. **Run Application**:
   ```bash
   python app.py
   ```
4. **Access**: `http://127.0.0.1:5000/`

## Details

- **Student**: Adelodun Abraham (23CG034020)
- **Algorithm**: Random Forest Regressor
