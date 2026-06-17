from pathlib import Path
import pandas as pd
OUT=Path('outputs/csv')
OUT.mkdir(parents=True, exist_ok=True)
model_comparison=pd.DataFrame([
    {'model':'Baseline CNN','test_accuracy':0.5248,'macro_f1':0.4800,'weighted_f1':0.5179,'model_type':'Trained from scratch','business_note':'Limited generalization under small and imbalanced data'},
    {'model':'MobileNetV2 Frozen','test_accuracy':0.8381,'macro_f1':0.8098,'weighted_f1':0.8350,'model_type':'Transfer learning','business_note':'Strong improvement from pretrained visual features'},
    {'model':'MobileNetV2 Fine-tuned','test_accuracy':0.8538,'macro_f1':0.8274,'weighted_f1':0.8542,'model_type':'Fine-tuned transfer learning','business_note':'Best model; fine-tuning adds smaller but useful improvement'}
])
class_distribution=pd.DataFrame([
    {'class_name':'cardboard','image_count':403}, {'class_name':'glass','image_count':501}, {'class_name':'metal','image_count':410}, {'class_name':'paper','image_count':594}, {'class_name':'plastic','image_count':482}, {'class_name':'trash','image_count':137}
])
reliability=pd.DataFrame([
    {'confidence_threshold':0.60,'accepted_predictions':355,'flagged_for_human_review':25,'accepted_percentage':0.934,'review_percentage':0.066,'accuracy_among_accepted':0.872},
    {'confidence_threshold':0.70,'accepted_predictions':336,'flagged_for_human_review':44,'accepted_percentage':0.884,'review_percentage':0.116,'accuracy_among_accepted':0.890},
    {'confidence_threshold':0.80,'accepted_predictions':305,'flagged_for_human_review':75,'accepted_percentage':0.803,'review_percentage':0.197,'accuracy_among_accepted':0.912},
    {'confidence_threshold':0.90,'accepted_predictions':251,'flagged_for_human_review':129,'accepted_percentage':0.661,'review_percentage':0.339,'accuracy_among_accepted':0.944}
])
model_comparison.to_csv(OUT/'final_model_comparison.csv', index=False)
class_distribution.to_csv(OUT/'class_distribution.csv', index=False)
reliability.to_csv(OUT/'confidence_reliability_screening.csv', index=False)
print('Prepared dashboard output CSV files.')
