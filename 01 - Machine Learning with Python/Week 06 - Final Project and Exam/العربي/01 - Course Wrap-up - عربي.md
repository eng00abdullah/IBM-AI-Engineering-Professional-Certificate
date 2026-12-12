# الـ Course Wrap-up

الكورس: Machine Learning with Python — الأسبوع 6: Final Project and Exam
الفيديو 1 من 1 (6 دقايق) — النسخة الإنجليزي: [[01 - Course Wrap-up]]

## الفكرة باختصار

ده فيديو ختام الكورس. مفيش خوارزميات جديدة — بيرجع على كل اللي الست موديولات غطوه ويفكرك القطع بتتركب إزاي مع بعض، عشان تشوف الخريطة كلها قبل الـ final project والامتحان.

الـ machine learning جزء من الـ AI: الداتا والخوارزميات بيخلوا الكمبيوتر يقلد طريقة البشر في التعلم واتخاذ القرار، ودقته بتتحسن مع الوقت. أمثلة الفيديو اليومية: الدكاترة بيستخدموا ML لاختيار الدوا الصح، والبنوك بتقرر الموافقة على القروض، ومواقع التجارة الإلكترونية بتولّد توصيات.

الموديلات بتتعلم بأربع طرق: supervised وunsupervised وsemi-supervised وreinforcement learning. الكورس ده غطى أول اتنين بعمق. اختيار التقنية بيعتمد على المشكلة ونوع الداتا والموارد المتاحة والنتيجة المطلوبة — أبداً على الخوارزمية اللي إنت بتحبها.

كل خوارزميات الكورس، مترتبة حسب نوع المشكلة:

![](../Charts/chart-algorithm-map.png)

## الـ supervised learning: الـ regression

الـ regression بيمثّل علاقة بين target مستمر وfeatures شارحة (الأسبوعين 2 و3).

- Simple regression: متغير مستقل واحد بيقدّر المتغير التابع؛ ممكن يكون خطي أو غير خطي.
- Multiple regression: أكتر من متغير مستقل. الـ multiple linear regression بيوسّع الموديل البسيط باتنين features أو أكتر.
- الـ polynomial والـ non-linear regression بيتنوا الخط لما العلاقة منحنية.
- Ridge وLasso بيضيفوا عقوبة regularization (الأسبوع 5) عشان المعاملات تفضل صغيرة ويحاربوا الـ overfitting.
- الـ regression tree بيتنبأ بقيم مستمرة عن طريق تقسيم الداتا بشكل متكرر لتعظيم الـ information gain وتقليل العشوائية جوه كل تقسيمة.
- KNN وSVM ليهم نسخ regressor كمان.

## الـ supervised learning: الـ classification

الـ classification بيتنبأ بـ labels — target فئوي بقيم منفصلة — على داتا جديدة (الأسبوعين 2 و3). تطبيقات الفيديو: فلترة الإيميلات، تحويل الكلام لنص، التعرف على خط اليد، التعرف البيومتري، تصنيف المستندات.

- Logistic regression: التدريب بيدور على الـ parameters اللي بتربط الـ input features بفئات الـ target بأقل خطأ. رغم الاسم، هو classifier.
- KNN: النقط المعلّمة بتصوّت لتعليم النقط الجديدة؛ بيشتغل classification وregression. محتاج scaling، والـ K بتتختار بالـ validation.
- SVM: كل instance نقطة في فضاء متعدد الأبعاد، والـ features إحداثيات؛ الموديل بيلاقي حد الفصل. الفيديو بيذكر التعرف على الكلام وكشف الشذوذ وفلترة الضوضاء كاستخدامات مناسبة.
- Decision tree: كل عقدة داخلية اختبار، وكل فرع نتيجة اختبار، وكل ورقة بتسند فئة. الـ ensembles (random forest وXGBoost) بيصلحوا الـ overfitting والـ variance بتوع الشجرة الواحدة (الأسبوع 3).

الخط الفاصل بين regression وclassification هو الـ target نفسه: مستمر يعني regression، فئوي يعني classification.

## الـ unsupervised learning (الأسبوع 4)

- الـ clustering بيجمّع النقط بالتشابه، من غير labels: أنواع الموسيقى، شرائح المستخدمين، شرائح السوق. K-means وDBSCAN/HDBSCAN والـ hierarchical clustering بيختلفوا في شكل الـ clusters وهل لازم تحدد K من الأول.
- الـ dimension reduction بيقلل عدد الـ features من غير ما يخسر معلومات مهمة. الداتا عالية الأبعاد صعبة في التحليل والتصور؛ PCA وt-SNE وUMAP بيبسطوها.
- الـ clustering والـ dimension reduction والـ feature engineering تقنيات مكمّلة: تقليل الأبعاد بيساعد في تصور الـ clusters، وبيفيد الـ feature engineering، وبيحسّن جودة الموديل وقابليته للتفسير.

## التقييم والـ validation (الأسبوع 5)

التقييم بيسأل الموديل بيتنبأ بالداتا اللي مشافهاش إزاي، بمقارنة التنبؤات بالـ ground-truth labels.

- Metrics الـ classification: accuracy وconfusion matrix وprecision وrecall (وF1). الـ accuracy لوحدها بتكدب على الداتا غير المتوازنة.
- Metrics الـ regression: MAE وMSE وRMSE وR2. موديلات الـ regression دايماً بتعمل خطأ ما؛ التقييم بيقيس حجمه.
- تقييم الـ unsupervised: مفيش labels، فبتحكم على جودة الأنماط — silhouette وDavies-Bouldin والـ explained variance — زائد الاستقرار والحس بالمجال.
- الـ model validation بيحسّن الموديل من غير ما يخاطر بأدائه على داتا مشافهاش: ظبط الـ hyperparameters على داتا التدريب والـ validation (cross-validation)، والمس الـ test set مرة واحدة في الآخر.
- فحص أداء الـ test قبل ما تخلص التحسين اسمه data snooping، وهو شكل من الـ data leakage. مفيش snooping في الـ validation الصح.

أدوات الـ ML بتدعم الـ pipeline كله — preprocessing وبناء وتقييم وتحسين ونشر — وبتبسّط الشغل التقيل زي التعامل مع الـ big data والتحليل الإحصائي:

![](../Charts/chart-pipeline.png)

## الكورس في جدول واحد

| الأسبوع | الموديول | غطى إيه | أهم الخوارزميات / الأفكار |
|---|---|---|---|
| 1 | Introduction to Machine Learning | إيه هو ML، أنواع التعلم، التطبيقات، أساسيات scikit-learn | Supervised قدام unsupervised، train-test split |
| 2 | Linear and Logistic Regression | التنبؤ بقيم مستمرة، وبعدين بفئات | Simple/multiple/polynomial regression، gradient descent، logistic regression، log loss |
| 3 | Building Supervised Learning Models | صندوق أدوات الـ classifiers وسلوك الموديلات | Decision trees، regression trees، SVM، KNN، bias-variance، ensembles (random forest وXGBoost) |
| 4 | Building Unsupervised Learning Models | بنية من غير labels | K-means، DBSCAN/HDBSCAN، hierarchical clustering، PCA، t-SNE، UMAP |
| 5 | Evaluating and Validating ML Models | قياس وتظبيط بأمانة | Confusion matrix، precision/recall/F1، MAE/RMSE/R2، silhouette، cross-validation، regularization، data leakage |
| 6 | Final Project and Exam | طبّق كل حاجة من الأول للآخر | Pipeline كامل على داتا حقيقية |

## الفيديو طالب منك إيه بعد كده

- استخدم ملخص كل موديول كمرجع سريع (الـ cheat sheets في النوتس دي بتعمل نفس الشغل).
- اعمل الـ practice assessment في آخر كل درس والـ graded assessment في آخر كل موديول.
- استخدم الـ hands-on labs والـ final project للتعرض العملي — القراءة عن الموديلات مش زي بنائها.

> [!tip]- تلميح
> ترانسكريبت الفيديو ده مولّد آلياً وبيبوّظ كام كلمة ("logistical regression" و"toning your model" و"reduced learning evaluation"). المعاني هي logistic regression وتظبيط الموديل وتقييم الموديل.

## جرّب بنفسك

1. من غير ما تبص على الخريطة: بنك عاوز يتنبأ بالمبلغ بالضبط اللي العميل هيصرفه الشهر الجاي، وبشكل منفصل هل هيسيب البنك ولا لأ. أنهي مهمة regression وأنهي classification، وهتبلّغ بأنهي metric لكل واحدة؟
2. عندك 50,000 سجل عميل من غير labels وعاوز شرائح تسويقية. أنهي عيلة خوارزميات، وهتحكم على النتيجة إزاي من غير labels؟

## لينكات

- Cheat sheet للكورس كله: [[Cheat Sheet - Week 06 - عربي]]
- أسئلة تدريبية: [[Practice Questions - Week 06 - عربي]]
