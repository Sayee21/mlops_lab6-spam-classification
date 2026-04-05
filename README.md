# Lab 6: Data labelling - Spam Classification MLOps Pipeline
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/) [![Scikit-learn](https://img.shields.io/badge/Scikit-learn-1.2+-orange.svg)](https://scikit-learn.org/) [![Snorkel](https://img.shields.io/badge/Snorkel-0.9+-purple.svg)](https://snorkel.ai/)

**95.8% accuracy** YouTube spam classifier using **zero hand-labeled data** through weak supervision, augmentation, and slicing.

## 🎯 What is Lab 6?
Northeastern University MLOps course lab implementing a **complete data-centric AI pipeline**:
1. **Weak Supervision** (Snorkel labeling functions)
2. **Data Augmentation** (rule-based transformations) 
3. **Data Slicing** (performance analysis by subgroups)

**Goal**: Build production-ready spam detector without manual labeling.

## 🚀 What I Accomplished



**State-of-the-art results** beating academic baselines using **data-centric techniques**.

## 🔧 Key Modifications (My Innovations)

### 1. Fixed Snorkel LabelModel (Original: Broken)

```python
@labeling_function()
def lf_spammy_author(x):  # MY ADDITION
    spammy_authors = ['youtube', 'channel', 'subscribe']
    return SPAM if any(kw in x.AUTHOR.lower() for kw in spammy_authors) else ABSTAIN
```

### 2. Custom Pandas Augmentation (Snorkel TFs Broken)

```python
def replace_spam_keywords(text):  # Replaced broken Snorkel TFs
def add_typos(text):              # 10% random typos
```
**Result**: **2x spam data** → **95.8% accuracy**

### 3. Fixed Data Slicing KeyError

**Discovered**: "Question" comments are weak slice (93.3% vs 94.9% baseline)

## 📊 Final Results Table
| Pipeline | Accuracy | Improvement |
|----------|----------|-------------|
| Snorkel Labeling | 89.3% | Baseline |
| Data Augmentation | **95.8%** | **+6.5%** |
| Data Slicing | 94.9% | +5.6% |

**Weak slice identified**: Questions (93.3%) - genuine vs sneaky spam confusion.

## 🛠️ How to Run This Lab

### Prerequisites
```bash
pip install snorkel scikit-learn pandas numpy joblib
```

### Folder Structure



### Run Notebooks (VS Code/Jupyter)
```bash
cd notebooks
jupyter notebook 01_custom_spam_labeling.ipynb
jupyter notebook 02_custom_spam_augmentation.ipynb  
jupyter notebook 03_custom_spam_slicing.ipynb
```

### Expected Outputs


## 🎓 Technical Contributions
1. **Production Engineering**: Fixed broken Snorkel imports with pandas equivalents
2. **Data-Centric Insight**: Discovered question comments as model weakness  
3. **MLOps Maturity**: Complete pipeline from raw data → production model
4. **Zero Manual Labeling**: 1564 labels generated automatically

## 🏆 Results Summary


**Built for Northeastern University MLOps Lab 6**  
**Author**: Sayee Aher - Data Analytics @ Northeastern University  
**Date**: 8 April 2026

