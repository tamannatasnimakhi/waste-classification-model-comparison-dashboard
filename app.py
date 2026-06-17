from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title='Waste Classification Model Comparison Dashboard', page_icon='♻️', layout='wide')
st.title('Waste Classification Model Comparison Dashboard')
st.caption('Portfolio project | CNN vs MobileNetV2 | Small and imbalanced image dataset | AI reliability and decision support')

csv_dir=Path('outputs/csv')
comparison=pd.read_csv(csv_dir/'final_model_comparison.csv')
class_distribution=pd.read_csv(csv_dir/'class_distribution.csv')
screening=pd.read_csv(csv_dir/'confidence_reliability_screening.csv')
best=comparison.sort_values(['macro_f1','test_accuracy'], ascending=False).iloc[0]

k1,k2,k3,k4=st.columns(4)
k1.metric('Models compared', len(comparison)); k2.metric('Best model', best['model']); k3.metric('Best accuracy', f"{best['test_accuracy']*100:.2f}%"); k4.metric('Best macro-F1', f"{best['macro_f1']:.3f}")
st.divider()
col1,col2=st.columns(2)
with col1:
    metric_df=comparison.melt(id_vars=['model','model_type'], value_vars=['test_accuracy','macro_f1','weighted_f1'], var_name='Metric', value_name='Score')
    fig=px.bar(metric_df, x='model', y='Score', color='Metric', barmode='group', title='Model performance comparison')
    st.plotly_chart(fig, use_container_width=True)
with col2:
    fig=px.bar(class_distribution, x='class_name', y='image_count', title='Dataset class distribution')
    st.plotly_chart(fig, use_container_width=True)
col3,col4=st.columns(2)
with col3:
    fig=px.line(screening, x='confidence_threshold', y=['accepted_percentage','review_percentage'], markers=True, title='Confidence threshold: accepted vs human review')
    st.plotly_chart(fig, use_container_width=True)
with col4:
    fig=px.line(screening, x='confidence_threshold', y='accuracy_among_accepted', markers=True, title='Accuracy among accepted predictions')
    st.plotly_chart(fig, use_container_width=True)
st.subheader('Model comparison table'); st.dataframe(comparison, use_container_width=True)
st.subheader('Reliability screening table'); st.dataframe(screening, use_container_width=True)
st.info('Portfolio note: dashboard outputs are prepared for presentation. The training pipeline can be rerun with dataset-resized.zip to regenerate outputs.')
