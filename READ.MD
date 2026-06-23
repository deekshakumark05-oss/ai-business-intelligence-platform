# AI-Powered Business Intelligence Platform

An end-to-end business intelligence platform built with Streamlit, combining machine learning, NLP-based querying, and interactive visualizations to support data-driven business decisions.

---

## Overview

This project analyzes the Superstore sales dataset (9,994 records) to provide:
- Sales prediction using a trained Random Forest Regressor
- A natural language query system for business insights
- AI-driven business reasoning and recommendations
- Interactive data visualizations
- AI-assisted visual storytelling prompts

---

## Features

### 📈 Sales Prediction Engine
Predicts sales based on Quantity, Discount, and Profit inputs using a Random Forest Regressor trained on historical Superstore data.

### 🧠 AI Business Reasoning
Generates contextual business recommendations based on profit and discount thresholds — flagging strong growth, risky discounting patterns, or stable trends.

### 💬 NLP Query System
Allows users to ask natural language business questions (e.g. "What about sales trends?") and receive relevant insights through keyword-based query matching.

### 📊 Data Visualization
Visualizes sales distribution using Seaborn and Matplotlib to help identify patterns and outliers in the dataset.

### 🎨 AI Visual Storytelling
Generates AI image-generation prompts (for tools like Midjourney/DALL-E) to visualize business growth concepts creatively.

### KPI Dashboard
Displays real-time metrics including total records, average sales, and average profit.

---

## Tech Stack

- **Frontend/App Framework:** Streamlit
- **Machine Learning:** Scikit-learn (Random Forest Regressor)
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Model Persistence:** Joblib

---

## Project Structure
