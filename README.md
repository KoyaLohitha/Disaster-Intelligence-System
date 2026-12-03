# 🛰️ Disaster Intelligence System

### AI-Based Satellite Image Building Damage Assessment

An AI-powered research prototype that classifies building damage from post-disaster satellite images using deep learning.

The system provides:
- Four-class building damage classification.
- Streamlit web dashboard for image uploads.
- FastAPI prediction endpoint.
- Grad-CAM visualization to highlight image regions influencing predictions.

> **Disclaimer:** This is an experimental research prototype. Predictions are not verified damage assessments and must not be used for emergency decisions.

## Damage Categories

1. No Damage
2. Minor Damage
3. Major Damage
4. Destroyed

## Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- MobileNetV3 (experimental model)
- Streamlit
- FastAPI
- OpenCV
- Matplotlib
- Scikit-learn

## Project Structure

```text
Disaster-Intelligence-System/
├── app/
├── configs/
├── Data/
├── docs/
├── models/
├── notebooks/
├── reports/
├── screenshots/
├── src/
├── tests/
├── LICENSE
├── README.md
└── requirements.txt
```

## Model Evaluation

The initial ResNet18 model achieved **43.83% validation accuracy** on the event-based validation split.

Other experimental models were also trained, but did not outperform the initial model.

The model has difficulty distinguishing damage severity classes. Manual dashboard tests also showed incorrect predictions.

## Explainability

Grad-CAM is used to visualize image regions that influence the model's prediction. These heatmaps are explanatory visualizations, not proof that a prediction is correct.

## Running the Application

### 1. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Start the FastAPI server

```powershell
python -m uvicorn app.api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 3. Start the Streamlit dashboard

Open a second terminal and run:

```powershell
streamlit run app/dashboard.py
```

Dashboard:

http://localhost:8501

## Screenshots

Application screenshots are available in the `screenshots/` folder.

## Dataset

This project uses the xBD / xView2 building damage assessment dataset.

The dataset is stored separately from the source code. Refer to the dataset's license and attribution requirements before sharing or redistributing data.

## Limitations

- Predictions are experimental and can be incorrect.
- Damage classes are imbalanced.
- Validation uses only two held-out disaster events.
- More training and evaluation are required.
- The system is not suitable for operational disaster response.

## Future Improvements

- Improve classification accuracy.
- Address class imbalance.
- Experiment with improved training strategies.
- Evaluate on additional disaster events.
- Improve Grad-CAM visualizations and reporting.

## License

See the `LICENSE` file for project licensing information. Dataset licensing is separate.


## Project Screenshots

### Dashboard Homepage
![Dashboard Homepage](screenshots/dashboard_homepage.png)

### Correct Prediction
![Correct Prediction](screenshots/correct_prediction.png)

### Incorrect Prediction
![Incorrect Prediction](screenshots/incorrect_prediction.png)

### Grad-CAM Heatmap
![Grad-CAM Heatmap](screenshots/gradcam_heatmap.png)

### FastAPI Swagger Documentation
![FastAPI Swagger](screenshots/fastapi_swagger.png)



