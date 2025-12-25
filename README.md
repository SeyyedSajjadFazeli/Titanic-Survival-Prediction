<div align="center">
  <img src="https://user-images.githubusercontent.com/26179770/103322108-e215d280-4a33-11eb-987d-140a8f891b6e.gif" alt="Titanic Animation" width="600"/>
  <h1>🚢 Titanic Survival Prediction 🚢</h1>
  <p>
    <b>A classic data science project to predict the survival of passengers on the Titanic using Machine Learning.</b>
  </p>

  <p>
    <a href="https://github.com/SeyyedSajjadFazeli/Titanic-Survival-Prediction/blob/main/LICENSE"><img src="https://img.shields.io/github/license/SeyyedSajjadFazeli/Titanic-Survival-Prediction?style=for-the-badge" alt="License"></a>
    <a href="#"><img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python" alt="Python Version"></a>
    <a href="#"><img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge" alt="Project Status"></a>
  </p>
</div>

---

This project dives into the famous Titanic dataset to build a predictive model. It demonstrates a complete, albeit basic, data science workflow: from cleaning the data and engineering features to training a model and evaluating its performance.

## 🇬🇧 English

### 📋 Table of Contents
1.  [Project Overview](#-project-overview)
2.  [Tech Stack](#-tech-stack)
3.  [Project Structure](#-project-structure)
4.  [Installation & Usage](#-installation--usage)
5.  [Methodology](#-methodology)
6.  [Results](#-results)
7.  [Contributing](#-contributing)
8.  [License](#-license)

### 🎯 Project Overview
The goal is to answer the question: "what sorts of people were more likely to survive?" using passenger data (i.e. name, age, gender, socio-economic class, etc.). We use a `RandomForestClassifier`, a powerful ensemble learning model, to make our predictions. This project serves as an excellent entry point into the world of classification problems in machine learning.

### 🛠️ Tech Stack
- **Language:** Python 3.9+
- **Libraries:**
  - `Pandas`: For data manipulation and analysis.
  - `Scikit-learn`: For building and evaluating the machine learning model.

### 📁 Project Structure
```
Titanic-Survival-Prediction/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── titanic_survival_prediction.py
└── train.csv  (Must be downloaded separately)
```

### 🚀 Installation & Usage
Follow these steps to get the project up and running on your local machine.

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/SeyyedSajjadFazeli/Titanic-Survival-Prediction.git
    cd Titanic-Survival-Prediction
    ```

2.  **Create and Activate a Virtual Environment (Recommended):**
    ```bash
    # For Windows
    python -m venv venv
    venv\Scripts\activate

    # For macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the Data:**
    - Download the `train.csv` file from the [Official Kaggle Titanic Competition Page](https://www.kaggle.com/c/titanic/data).
    - Place the file in the root directory of the project.

5.  **Run the Script:**
    ```bash
    python titanic_survival_prediction.py
    ```
    The script will output the model's accuracy and a prediction for a sample passenger.

### 🔬 Methodology
1.  **Data Loading:** The `train.csv` dataset is loaded into a Pandas DataFrame.
2.  **Data Cleaning:** Missing values in the `Age` column are imputed using the mean age of all passengers.
3.  **Feature Engineering:** The categorical `Sex` feature is converted into a numerical format (`0` for male, `1` for female) to be used by the model.
4.  **Feature Selection:** A subset of the most relevant features (`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`) is chosen to train the model.
5.  **Model Training:** The data is split into training (80%) and testing (20%) sets. A `RandomForestClassifier` is trained on the training data.
6.  **Prediction:** The trained model is used to predict the survival of a hypothetical passenger.

### ✨ Results
The model achieves an accuracy of approximately **82.12%** on the test set, demonstrating a strong ability to predict survival based on the selected features. The most influential features identified by the model are typically `Sex`, `Pclass`, and `Age`, confirming historical accounts.

### 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/SeyyedSajjadFazeli/Titanic-Survival-Prediction/issues).

### 📄 License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---
---
<br>

<div dir="rtl">

## 🇮🇷 فارسی

### 📋 فهرست مطالب
۱. [نگاه کلی به پروژه](#-نگاه-کلی-به-پروژه)
۲. [تکنولوژی‌های استفاده شده](#-تکنولوژیهای-استفاده-شده)
۳. [ساختار پروژه](#-ساختار-پروژه-1)
۴. [نصب و راه‌اندازی](#-نصب-و-راهاندازی)
۵. [متدولوژی و فرآیند کار](#-متدولوژی-و-فرآیند-کار)
۶. [نتایج](#-نتایج-1)
۷. [مشارکت در پروژه](#-مشارکت-در-پروژه)
۸. [مجوز (لایسنس)](#-مجوز-لایسنس-1)

### 🎯 نگاه کلی به پروژه
هدف این پروژه، پاسخ به این سوال است: "چه نوع افرادی شانس بیشتری برای زنده ماندن در فاجعه تایتانیک داشته‌اند؟". این کار با تحلیل داده‌های مسافران (مانند سن، جنسیت، کلاس اقتصادی-اجتماعی و...) انجام می‌شود. ما از یک مدل قدرتمند یادگیری گروهی به نام `RandomForestClassifier` برای پیش‌بینی استفاده می‌کنیم. این پروژه یک نقطه شروع عالی برای ورود به دنیای مسائل طبقه‌بندی در یادگیری ماشین است.

### 🛠️ تکنولوژی‌های استفاده شده
- **زبان:** پایتون 3.9 و بالاتر
- **کتابخانه‌ها:**
  - `Pandas`: برای مدیریت، پاک‌سازی و تحلیل داده‌ها.
  - `Scikit-learn`: برای ساخت، آموزش و ارزیابی مدل یادگیری ماشین.

### 📁 ساختار پروژه
```
Titanic-Survival-Prediction/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── titanic_survival_prediction.py
└── train.csv  (باید جداگانه دانلود شود)
```

### 🚀 نصب و راه‌اندازی
برای اجرای پروژه روی سیستم خود، مراحل زیر را دنبال کنید.

۱. **کلون کردن ریپازیتوری:**
    ```bash
    git clone https://github.com/SeyyedSajjadFazeli/Titanic-Survival-Prediction.git
    cd Titanic-Survival-Prediction
    ```

۲. **ایجاد و فعال‌سازی محیط مجازی (توصیه می‌شود):**
    ```bash
    # برای ویندوز
    python -m venv venv
    venv\Scripts\activate

    # برای مک یا لینوکس
    python3 -m venv venv
    source venv/bin/activate
    ```

۳. **نصب نیازمندی‌ها:**
    ```bash
    pip install -r requirements.txt
    ```

۴. **دانلود داده‌ها:**
    - فایل `train.csv` را از [صفحه رسمی مسابقه تایتانیک در Kaggle](https://www.kaggle.com/c/titanic/data) دانلود کنید.
    - فایل را در پوشه اصلی پروژه قرار دهید.

۵. **اجرای اسکریپت:**
    ```bash
    python titanic_survival_prediction.py
    ```
    اسکریپت پس از اجرا، دقت مدل و یک پیش‌بینی نمونه را در خروجی نمایش می‌دهد.

### 🔬 متدولوژی و فرآیند کار
۱. **بارگذاری داده:** مجموعه داده `train.csv` در یک دیتافریم Pandas بارگذاری می‌شود.
۲. **پاک‌سازی داده:** مقادیر ناموجود (خالی) در ستون `Age` با میانگین سن تمام مسافران جایگزین می‌شود.
۳. **مهندسی ویژگی:** ویژگی دسته‌بندی `Sex` (جنسیت) به فرمت عددی (`۰` برای مرد، `۱` برای زن) تبدیل می‌شود تا برای مدل قابل استفاده باشد.
۴. **انتخاب ویژگی:** زیرمجموعه‌ای از ویژگی‌های کلیدی (`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`) برای آموزش مدل انتخاب می‌شوند.
۵. **آموزش مدل:** داده‌ها به دو بخش آموزشی (۸۰٪) و آزمایشی (۲۰٪) تقسیم می‌شوند. یک مدل `RandomForestClassifier` بر روی داده‌های آموزشی، آموزش داده می‌شود.
۶. **پیش‌بینی:** از مدل آموزش‌دیده برای پیش‌بینی سرنوشت یک مسافر فرضی استفاده می‌شود.

### ✨ نتایج
مدل به دقتی در حدود **۸۲.۱۲٪** بر روی داده‌های آزمایشی دست می‌یابد که نشان‌دهنده توانایی بالای آن در پیش‌بینی بقا بر اساس ویژگی‌های انتخاب شده است. مهم‌ترین ویژگی‌های شناسایی شده توسط مدل معمولاً `Sex` (جنسیت)، `Pclass` (کلاس بلیط) و `Age` (سن) هستند که با روایت‌های تاریخی مطابقت دارد.

### 🤝 مشارکت در پروژه
از مشارکت، گزارش مشکلات و ارائه پیشنهاد برای ویژگی‌های جدید استقبال می‌شود! برای این کار می‌توانید به [صفحه Issues](https://github.com/SeyyedSajjadFazeli/Titanic-Survival-Prediction/issues) مراجعه کنید.

### 📄 مجوز (لایسنس)
این پروژه تحت مجوز MIT منتشر شده است. برای جزئیات بیشتر به فایل [LICENSE](LICENSE) مراجعه کنید.

</div>
