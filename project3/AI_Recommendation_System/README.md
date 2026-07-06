# 🤖 AI Course Recommendation System

A beginner-friendly Python project that recommends online courses based on your interests using **TF-IDF** and **Cosine Similarity** — no model training required!

---

## 📌 Project Overview

This is a **content-based recommendation system** built entirely in Python. You type in your interests (e.g. Python, AI, Data Science) and the system finds the most relevant courses from a dataset by comparing text similarity.

**How it works:**
1. Course skills are converted to numerical vectors using **TF-IDF**
2. Your interests are converted to a vector the same way
3. **Cosine Similarity** measures how close your interests are to each course
4. The **Top 5** most similar courses are displayed

---

## 📁 Project Structure

```
AI_Recommendation_System/
├── main.py          ← main program with all functions
├── courses.csv      ← dataset of 20 courses
├── requirements.txt ← dependencies
└── README.md        ← this file
```

---

## 📚 Dataset (`courses.csv`)

20 courses across 7 categories:

| Category          | Example Courses                         |
|-------------------|-----------------------------------------|
| Programming       | Python for Beginners, JavaScript        |
| Data Science      | Data Science with Python, SQL Analysis  |
| Machine Learning  | Machine Learning A-Z, Feature Eng.      |
| AI                | Deep Learning, NLP, Computer Vision     |
| Web Development   | Django, React JS, Flask API             |
| Mobile Dev        | Android App Development                 |
| Cloud             | Cloud Computing with AWS                |

**Columns:**
- `Course Name` — title of the course
- `Category` — topic area
- `Skills` — keywords describing what the course teaches

---

## 🛠️ Libraries Used

| Library        | Purpose                                      |
|----------------|----------------------------------------------|
| `pandas`       | Load and manage the CSV dataset              |
| `scikit-learn` | TfidfVectorizer + Cosine Similarity          |

---

## ⚙️ Installation

### 1. Make sure Python is installed
```bash
python --version   # should be 3.8 or higher
```

### 2. Navigate to the project folder
```bash
cd AI_Recommendation_System
```

### 3. (Optional but recommended) Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

```bash
python main.py
```

---

## 💬 Sample Interaction

```
=======================================================
   Welcome to the AI Course Recommendation System
=======================================================
[INFO] Dataset loaded successfully — 20 courses found.

-------------------------------------------------------
  🎯  AI Course Recommendation System
-------------------------------------------------------
Enter your interests (e.g. Python, AI, Data Science)
You can enter multiple interests separated by commas.

Your interests: python, machine learning, ai

-------------------------------------------------------
  🏆  Top 5 Recommended Courses for You
-------------------------------------------------------

  #1  Machine Learning A-Z
       Category : Machine Learning
       Match    : 62.3 %

  #2  AI and Machine Learning Basics
       Category : AI
       Match    : 58.1 %

  #3  Deep Learning with TensorFlow
       Category : AI
       Match    : 41.7 %

  #4  Data Science with Python
       Category : Data Science
       Match    : 38.4 %

  #5  Feature Engineering for ML
       Category : Machine Learning
       Match    : 35.2 %

-------------------------------------------------------
  ✅  Recommendation complete! Happy Learning 🚀
-------------------------------------------------------

Would you like to search again? (yes / no): no

  👋  Thank you for using the AI Recommendation System. Goodbye!
```

---

## 🔍 Try These Interest Inputs

| Input                        | Expected Top Results             |
|------------------------------|----------------------------------|
| `python, data science`       | Data Science, SQL, Visualization |
| `web development, javascript`| React, Django, Flask, HTML CSS   |
| `ai, deep learning`          | Deep Learning, NLP, CV, RL       |
| `machine learning`           | ML A-Z, Feature Engineering      |
| `cloud, aws`                 | Cloud Computing with AWS         |

---

## 🚀 Future Improvements

1. **Larger dataset** — add 100+ real courses from Coursera / Udemy
2. **Collaborative filtering** — recommend based on what similar users liked
3. **Web interface** — wrap it in Flask or Streamlit for a GUI
4. **User profile** — save interests and track recommendations over time
5. **Rating system** — allow users to rate courses and improve suggestions

---

## 👨‍💻 Author

Built as a beginner-friendly AI/ML project template.  
Great for learning TF-IDF, Cosine Similarity, and pandas in one go!
