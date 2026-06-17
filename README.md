# Waste Classification Model Comparison Dashboard

Portfolio project for **AI model comparison**, **transfer learning**, and **classification reliability analysis**.

## Project Summary

This project compares a baseline CNN with MobileNetV2 transfer learning for six-class waste image classification under small and imbalanced dataset conditions.

## Keywords

Machine learning • deep learning • image classification • transfer learning • MobileNetV2 • CNN baseline • class imbalance • macro-F1 • confidence screening • AI reliability • model comparison

## Tools

Python • TensorFlow/Keras • Pandas • Scikit-learn • Streamlit • Plotly

## Business Questions

- Does transfer learning improve performance compared with a CNN trained from scratch?
- How does small and imbalanced data affect classification reliability?
- Which model provides the strongest generalization?
- How can confidence thresholds support human-in-the-loop review?
- What are the practical limitations of AI classification systems?

## Features

- CNN vs MobileNetV2 comparison
- Transfer learning and fine-tuning workflow
- Class imbalance awareness
- Macro-F1 and weighted-F1 evaluation
- Confidence-based reliability screening
- Streamlit dashboard for results communication

## Run Dashboard

```bash
pip install -r requirements.txt
python prepare_dashboard_outputs.py
streamlit run app.py
```

## Run Full Training Pipeline

Place `dataset-resized.zip` in the project root, then run:

```bash
python train_pipeline.py --dataset_zip dataset-resized.zip
```

## Data Note

The dataset is not included in this repository. The dashboard includes prepared result files for portfolio presentation. The training pipeline can regenerate outputs when the dataset is available.
