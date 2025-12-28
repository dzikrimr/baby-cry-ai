# Cry Analyzer AI

An AI-powered baby cry detection and classification system that analyzes audio to identify different types of baby cries and sounds.

## Features

- **Cry Classification**: Classifies baby cries into categories like belly_pain, discomfort, hungry, tired, scared, lonely, etc.
- **Sound Detection**: Also detects non-cry sounds like laugh, noise, and silence
- **Real-time Analysis**: Live audio capture and analysis using microphone
- **Data Augmentation**: Automatic data augmentation to balance dataset
- **Model Conversion**: Convert trained models to TensorFlow Lite for mobile deployment
- **MFCC Feature Extraction**: Uses Mel-frequency cepstral coefficients for audio feature extraction

## Categories

The model can classify audio into the following categories:
- belly_pain
- burping
- cold_hot
- discomfort
- hungry
- laugh
- noise
- silence
- tired
- scared
- lonely

## Project Structure

```
cry-analyzer-ai/
├── data_preparation/
│   ├── prepare_data.py      # Data preprocessing and MFCC extraction
│   ├── augment_data.py      # Data augmentation for balanced dataset
│   ├── convert_to_tflite.py # Convert model to TFLite format
│   └── test_tflite.py       # Test TFLite model
├── training/
│   └── train_model.py       # CNN model training
├── models/
│   └── evaluate_model.py    # Model evaluation
├── results/
│   └── check_dataset.py     # Dataset analysis
├── dataset/                 # Audio dataset (organized by categories)
├── processed/               # Processed data (npy files)
├── models/                  # Trained models
├── test_cry_detection.py    # Real-time cry detection
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/cry-analyzer-ai.git
cd cry-analyzer-ai
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Required packages:
- tensorflow
- librosa
- numpy
- scikit-learn
- sounddevice
- soundfile

## Usage

### Data Preparation

1. Place your audio files in the `dataset/` directory, organized by category folders
2. Run data augmentation:
```bash
python data_preparation/augment_data.py
```

3. Prepare data for training:
```bash
python data_preparation/prepare_data.py
```

### Training

Train the CNN model:
```bash
python training/train_model.py
```

### Testing

Test real-time cry detection:
```bash
python test_cry_detection.py
```

### Model Evaluation

Evaluate the trained model:
```bash
python models/evaluate_model.py
```

### Convert to TFLite

Convert the model for mobile deployment:
```bash
python data_preparation/convert_to_tflite.py
```

## Model Architecture

The system uses a Convolutional Neural Network (CNN) with:
- Conv1D layers for feature extraction
- Batch normalization
- Dropout for regularization
- Dense layers for classification
- Softmax output for multi-class classification

## Audio Processing

- Sample rate: 22050 Hz
- Feature extraction: 40 MFCC coefficients
- Audio duration: 5 seconds for real-time analysis

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with TensorFlow and Librosa
- Inspired by baby cry detection research
- Dataset augmentation techniques for improved model performance