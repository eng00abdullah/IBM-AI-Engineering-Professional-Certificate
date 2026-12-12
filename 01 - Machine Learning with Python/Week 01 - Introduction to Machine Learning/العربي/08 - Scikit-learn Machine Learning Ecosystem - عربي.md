# منظومة الـ Scikit-learn للـ Machine Learning

الكورس: Machine Learning with Python — الأسبوع 1: Introduction to Machine Learning
الفيديو 8 من 8 (5 دقايق) — النسخة الإنجليزي: [[08 - Scikit-learn Machine Learning Ecosystem]]

## الفكرة باختصار

منظومة الـ ML هي مجموعة الأدوات والأطر والمكتبات والمنصات والعمليات اللي بتدعم بناء ونشر وإدارة موديلات الـ ML. في بايثون، الـ stack الأساسي هو NumPy و pandas و SciPy و Matplotlib و scikit-learn.

## الـ stack بتاع بايثون

| المكتبة | مبنية على | بتعمل إيه |
| ---- | ---- | ---- |
| NumPy | - | حوسبة عددية فعالة على مصفوفات كبيرة متعددة الأبعاد |
| pandas | NumPy و Matplotlib | تحليل الداتا وتنضيفها وتصويرها و DataFrames |
| SciPy | NumPy | حوسبة علمية: optimization و integration و linear regression |
| Matplotlib | NumPy | تصوير بياني قابل للتخصيص بشكل كبير |
| scikit-learn | NumPy و SciPy و Matplotlib | موديلات ML كلاسيكية |

## الـ Scikit-learn

- مكتبة ML مجانية لبايثون، فيها خوارزميات classification و regression و clustering و dimensionality reduction.
- توثيق ممتاز ومجتمع كبير.
- معظم الـ pipeline بتاع الـ ML متطبق فيها أصلاً: تنضيف الداتا والـ scaling واختيار الـ features واستخراجها وتقسيم train/test وتجهيز الموديل وتدريبه وضبط الـ hyperparameters بالـ cross-validation والتنبؤ والتقييم وتصدير الموديل.
- الموديل بياخد كام سطر كود بس.

## الـ workflow بتاع sklearn من الفيديو

مثال: داتا X و target Y، الاتنين NumPy arrays.

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import pickle

# 1. نعمل scale للداتا
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. نقسم: 33% للاختبار
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, Y, test_size=0.33, random_state=0)

# 3. نعمل classifier (support vector classification)
clf = SVC(gamma=0.001, C=100.)

# 4. ندربه
clf.fit(X_train, y_train)

# 5. نتنبأ على الـ test set
y_pred = clf.predict(X_test)

# 6. نقيّم بالـ confusion matrix
print(confusion_matrix(y_test, y_pred))

# 7. نحفظ الموديل عشان نستخدمه بعدين
with open("model.pkl", "wb") as f:
    pickle.dump(clf, f)
```

النسخة الكاملة القابلة للتشغيل من الـ workflow ده موجودة في `week01_code.py` في فولدر الأسبوع.

## رسمة

```mermaid
flowchart LR
    A[داتا خام] --> B[تجهيز: تنضيف و scale واختيار features]
    B --> C[تقسيم train / test]
    C --> D[تدريب الموديل]
    D --> E[التنبؤ]
    E --> F[التقييم]
    F --> G[تصدير الموديل]
```

> [!tip]- تلميح
> كل موديل في sklearn بيشتغل بنفس الطريقة: نعمله، ننادي fit على داتا التدريب، وننادي predict على داتا جديدة. لما تتعلم النمط ده، تقدر تستخدم أي موديل في المكتبة تقريباً.

## جرّب بنفسك

1. الـ `fit` بتعمل إيه، والـ `predict` بتعمل إيه؟
2. ليه بنقسم الداتا لـ train و test بدل ما نختبر على داتا التدريب نفسها؟

## لينكات

- اللي قبله: [[07 - Tools for Machine Learning - عربي]]
- اللي بعده: [[Cheat Sheet - Week 01 - عربي]]
