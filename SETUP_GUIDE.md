# ISL Static Sign Recognition - Project Setup

Install dependencies and setup the project for training and inference.

## Installation

```bash
# Clone or navigate to project directory
cd isl_static_rf

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset Structure

Your Mendeley Data folder should be organized as:

```
data/raw/
├── Kids/
│   ├── Full Sleeves/
│   │   ├── A/
│   │   │   ├── image1.jpeg
│   │   │   ├── image2.jpeg
│   │   │   └── ...
│   │   ├── B/
│   │   └── ...
│   └── Half Sleeves/
│       ├── A/
│       └── ...
├── Teenagers/
│   ├── Full Sleeves/
│   └── Half Sleeves/
└── Adults/
    ├── Full Sleeves/
    └── Half Sleeves/
```

## Project Workflow

### 1. Setup & Configuration
```bash
# Review and update configs/config.yaml
# Ensure data paths point to your Mendeley dataset
```

### 2. Extract Landmarks (Build Dataset)
```bash
# Process all raw images, extract MediaPipe landmarks
python -m src.training.train_static_rf --mode extract_only
```

### 3. Train Random Forest Model
```bash
# Train model on extracted landmarks
python -m src.training.train_static_rf --mode train
```

### 4. Run Web Application
```bash
# Launch Streamlit webapp
streamlit run app/webapp.py
```

## Features

- **Real-time Camera Feed**: Live webcam with landmark overlay
- **Sign Recognition**: Predicts ISL static signs using Random Forest
- **Live Subtitles**: Shows predicted sign label in real-time
- **Transcript History**: View all detected signs with timestamps
- **Export Functionality**: Download transcript as .txt or .csv

## Project Structure

```
isl_static_rf/
├── configs/
│   └── config.yaml                 # All configuration settings
├── data/
│   ├── raw/                        # Downloaded ISL dataset
│   └── processed/                  # Extracted landmarks
├── models/
│   ├── rf_model.joblib             # Trained Random Forest
│   └── label_encoder.joblib        # Label encoder
├── logs/
│   └── *.log                       # Training and inference logs
├── src/
│   ├── config/
│   │   └── config_loader.py        # Load YAML configuration
│   ├── features/
│   │   └── mediapipe_landmarks.py  # Landmark extraction
│   ├── data/
│   │   └── build_dataset.py        # Dataset builder
│   ├── models/
│   │   ├── random_forest.py        # Random Forest model
│   │   └── persistence.py          # Model save/load
│   ├── training/
│   │   └── train_static_rf.py      # Training orchestrator
│   ├── inference/
│   │   └── predict_static.py       # Single-frame prediction
│   └── utils/
│       ├── logging_utils.py        # Logging setup
│       └── preprocessing.py        # Data normalization
├── app/
│   └── webapp.py                   # Streamlit web application
├── tests/
│   ├── test_landmarks.py           # Unit tests
│   └── test_model_rf.py            # Model tests
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Training Tips

- **First run**: Extract landmarks only with `--mode extract_only` to see if MediaPipe works
- **Check logs**: Review `logs/training.log` for any issues
- **Performance**: Training on CPU takes 2-10 minutes depending on your hardware
- **Hyperparameters**: Adjust in `configs/config.yaml` (n_estimators, max_depth, etc.)

## Inference Speed

- **Per frame**: ~50-100ms on CPU (including MediaPipe + RF prediction)
- **FPS**: ~10-20 FPS real-time on laptop CPU
- **Model size**: ~50MB (Random Forest + MediaPipe)

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Module not found" error | Run `pip install -r requirements.txt` again |
| MediaPipe not detecting hands | Ensure good lighting, hand is visible, distance ~1-3 feet |
| Low accuracy | Check dataset quality, ensure proper camera angle for training |
| Slow inference | Normal on CPU; add frame skipping in webapp (process every 2nd frame) |

## Next Steps

1. Download ISL dataset from Mendeley Data
2. Update `configs/config.yaml` with your dataset path
3. Run extraction and training
4. Launch the web app
5. Test with real sign gestures

## License & Attribution

This project uses the ISL Static Gesture Dataset from Mendeley Data:
> Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals
> Published: 24 August 2022 | DOI: 10.17632/7tsw22y96w.1


