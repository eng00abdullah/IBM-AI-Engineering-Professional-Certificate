# ملخص قوانين الأسبوع 1: مقدمة عن الـ Machine Learning

## الـ AI والـ ML والـ deep learning

- الـ Artificial intelligence: أي تقنية تخلي الماكينات تحاكي الذكاء البشري.
- الـ Machine learning: جزء من الـ AI، الأنظمة بتتعلم الأنماط من الداتا.
- الـ Deep learning: جزء من الـ ML، شبكات عصبية بكذا طبقة. محتاج داتا كتير وحوسبة كبيرة.

## خطوات الـ ML

جمع الداتا ← تجهيزها ← تدريب الموديل ← تقييمه ← نشره.

## أنواع الـ machine learning

- الـ Supervised: داتا labeled والناتج معروف. Classification (فئة) أو regression (رقم).
- الـ Unsupervised: داتا unlabeled. Clustering (مجموعات) أو dimensionality reduction (تقليل الـ features، زي PCA و t-SNE).
- الـ Semi-supervised: labeled + unlabeled مع بعض.
- الـ Reinforcement: agent بيتعلم بالمكافآت والعقوبات في بيئة.

## دورة حياة موديل الـ ML

تعريف المشكلة ← جمع الداتا وتجهيزها ← اختيار الموديل ← التدريب ← التقييم والضبط ← النشر ← المراقبة. والدورة بتتكرر: بنرجع لورا لما الأداء يقع.

اختيار الموديل: نوع المشكلة وحجم الداتا والحاجة للتفسير وموارد الحوسبة. ابدأ بالبسيط.

## عالم البيانات مقابل مهندس الـ AI

- عالم البيانات: بيحلل الداتا ويطلع insights ويوصل النتايج. الأدوات: Python و R و SQL و Tableau و Power BI.
- مهندس الـ AI: بيبني وينشر أنظمة AI في الإنتاج. الأدوات: TensorFlow و PyTorch و Docker و Kubernetes والمنصات السحابية.
- بيشتغلوا مع بعض: عالم البيانات بيبني الموديل، ومهندس الـ AI بينشره ويكبره.

## الـ stack بتاع بايثون للـ ML

- NumPy: مصفوفات عددية. pandas: DataFrames وتنضيف الداتا. SciPy: حوسبة علمية.
- Matplotlib: رسوم. Seaborn: رسوم إحصائية.
- scikit-learn: ML كلاسيكي (classification و regression و clustering و dimensionality reduction).
- TensorFlow (جوجل) و PyTorch (Meta) و Keras: deep learning.
- Jupyter Notebooks و Google Colab (GPU/TPU مجانية) و VS Code.
- السحابة: AWS SageMaker و Azure ML و GCP Vertex AI.

## نمط الـ sklearn

نعمل موديل، و `fit` على داتا التدريب، و `predict` على داتا جديدة، ونقيّم، ونصدّر (pickle).

```python
clf = SVC(gamma=0.001, C=100.)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

## لينكات

- [[01 - Course Introduction - عربي]]
- [[02 - IBM AI Engineering PC Overview - عربي]]
- [[03 - An Overview of Machine Learning - عربي]]
- [[04 - Machine Learning Model Lifecycle - عربي]]
- [[05 - A Day in the life of a Machine Learning Engineer - عربي]]
- [[06 - Data Scientist vs AI Engineer - عربي]]
- [[07 - Tools for Machine Learning - عربي]]
- [[08 - Scikit-learn Machine Learning Ecosystem - عربي]]
