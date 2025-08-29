# Machine Learning Models for Prediction of Aurora Kinase A and Aurora Kinase B  

This repository contains code and resources for training **Machine Learning (ML)** and **Graph Neural Network (GNN)** models to predict Aurora Kinase A and Aurora Kinase B activity.  

---

## 📦 Environments & Dependencies  

- The dependencies required for **ML models** are listed in:  
  - [`ML_environment.yml`](./ML_environment.yml)  

- The dependencies required for **GNN models** are listed in:  
  - [`GNN_requirements.txt`](./GNN_requirements.txt)  

---

## 📂 Repository Structure  

The repository is organized as follows:  

- **`Kinase A/`**  
- **`Kinase B/`**  

Each directory contains three modeling approaches based on input feature representation:  

1. **Atom-Level Feature Based**  
2. **Descriptor Based**  
3. **Fingerprint Based**  

Within each approach-specific directory, you will find:  

- 📝 Code for model training  
- 📊 Datasets used for experiments  
- 💾 Saved Models in both:  
  - **Pickle (`.pkl`)** format  
  - **PyTorch (`.pt`)** format  

---

## 💡 Notes  

- **`.pkl` files** → store models serialized with **pickle** (commonly ML models like RandomForest, XGBoost, etc.).  
- **`.pt` files** → store models saved using **PyTorch** (typically deep learning models).  

---
