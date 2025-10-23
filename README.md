# Brain Tumor Detection using CNN and Transfer Learning 🧠

This project implements a deep learning model to classify MRI brain scans into four categories: **glioma, meningioma, pituitary tumor, and no tumor**. Leveraging **VGG16 Transfer Learning** with image augmentation, the model achieves an overall accuracy of **~89%** on the test set and demonstrates strong performance across all tumor types.

---

## Key Highlights
- **Transfer Learning:** Uses VGG16 pre-trained on ImageNet for robust feature extraction.
- **Data Augmentation:** Brightness and contrast variations enhance model generalization.
- **Interactive Interface:** Streamlit app allows uploading MRI scans and obtaining predictions with confidence scores.
- **High Accuracy:** Excellent precision, recall, and F1-scores for all tumor categories.

---

## Opportunities for Enhancement
While the model already performs strongly, it can be further improved by:
- Expanding the dataset with more diverse MRI scans to capture even broader variations.
- Fine-tuning the pre-trained layers for domain-specific features.
- Exploring advanced architectures or augmentation strategies for increased robustness.

These improvements can make the model even more effective for practical applications while maintaining high interpretability.

---
Link: https://brain-tumor-prediction-sm.streamlit.app/