# الـ Supervised Learning with KNN

الكورس: Machine Learning with Python — الأسبوع 3: Building Supervised Learning Models
الفيديو 5 من 6 (6 دقايق) — النسخة الإنجليزي: [[05 - Supervised Learning with KNN]]

## الفكرة باختصار

الـ K-nearest neighbors (KNN) هو supervised algorithm بسيط وبديهي للـ classification والـ regression. هو non-parametric و lazy learning: مش بيبني موديل صريح أثناء الـ training. هو بس بيحفظ الـ training data وبيعمل التنبؤ وقت الاستعلام، من أقرب الأمثلة. والـ K هو عدد أقرب الجيران اللي بناخدهم في الاعتبار.

## الـ majority vote

تخيّل scatter plot فيه class اتنين، نقط حمرا ونقط زرقا، ونقطة جديدة من غير label. الـ KNN بيبص على أقرب K جيران للنقطة الجديدة، باستخدام distance metric زي الـ Euclidean distance.

- مع K = 3، بياخد أقرب 3 نقط. لو 2 منهم حمرا و 1 زرقا، النقطة الجديدة بتتصنف حمرا بالـ majority vote.
- مع K = 5، بياخد أقرب 5 نقط وبياخد الـ majority class بتاعتهم برضه.

الرسمة اللي تحت بتوضح حالة الـ K = 3: الدايرة المتقطعة فيها أقرب 3 جيران، 2 حمرا و 1 زرقا، فالنقطة الجديدة حمرا.

![](../Charts/chart-knn.png)

## اختيار الـ K

اختيار الـ K بيحدد شكل الموديل:

- الـ K الصغير، زي 1، بيخلي الموديل حساس أوي للـ noise والـ outliers: variance عالية، وممكن يعمل overfit.
- الـ K الكبير بينعّم الـ decision boundary، وبيقلل الـ variance بس بيزوّد الـ bias، وممكن يعمل underfit.
- قاعدة شائعة إن الـ K يبقى الجذر التربيعي لعدد الـ training samples، أو نستخدم الـ cross-validation: نقسّم الداتا لـ folds، ندرّب على شوية ونختبر على الباقي، ونختار الـ K اللي أداؤه أحسن.

## الـ distance metrics والـ scaling

أشهر metric هو الـ Euclidean distance، المسافة المستقيمة بين نقطتين. وفي غيرها زي الـ Manhattan distance اللي بتتقاس على خطوط الشبكة، والـ Minkowski distance اللي بتعمّم الاتنين. اختيار الـ metric بيفرق، خصوصاً لما الـ features تكون بمقاييس مختلفة — وعشان كده الـ feature scaling (الـ standardization أو الـ normalization) مهم في الـ KNN. من غير scaling، الـ feature اللي الـ range بتاعها كبير بيسيطر على حساب المسافة والـ features التانية مش بتتحسب تقريباً.

## الـ KNN للـ regression

الـ KNN بيشتغل regression كمان. بدل الـ majority vote، التنبؤ بيبقى متوسط قيم الـ target بتاع أقرب K جيران. عشان نتوقع سعر بيت، الـ KNN regression بيبص على أقرب K بيوت شبهه وبياخد متوسط أسعارهم. الطريقة دي بديهية وبتشتغل كويس لما العلاقة بين الـ features والـ target تكون محلية.

## الـ weighting بتاع الجيران

في الوضع الافتراضي كل الجيران بيتحسبوا زي بعض. بس ممكن كمان نستخدم الـ distance weighting، بحيث الجيران الأقرب يبقى تأثيرهم أكبر من الأبعد. في sklearn ده الـ `weights` parameter: `"uniform"` للتساوي، و `"distance"` للـ weighting حسب المسافة. الـ distance weighting بيحسّن الأداء لما الجيران يكونوا على مسافات مختلفة أوي من نقطة الاستعلام.

## المميزات والعيوب

المميزات: بسيط في الفهم والتطبيق، مش بيفترض حاجة عن توزيع الداتا، وبيتعامل مع مشاكل الـ multi-class بشكل طبيعي.

العيوب: مكلف على الـ datasets الكبيرة، لأن كل تنبؤ محتاج حساب المسافات لكل نقط الـ training؛ وحساس للـ features اللي ملهاش لازمة وللـ curse of dimensionality، اللي فيه المسافات بتبطل يبقى ليها معنى في الأبعاد العالية؛ ومحتاج feature scaling واختيار دقيق للـ K.

## الكود (sklearn)

```python
from sklearn.neighbors import KNeighborsClassifier

clf = KNeighborsClassifier(n_neighbors=5, weights="uniform")
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

الفيديو بيبني KNN classifier، وبيقيّم الـ accuracy بتاعه، وبيرسم الـ decision boundary.

> [!tip]- تلميح
> الـ KNN معندوش خطوة training حقيقية — الـ "fitting" بيخزّن الداتا بس. كل الشغل بيحصل وقت التنبؤ، وعشان كده بيبقى بطيء على الـ datasets الكبيرة.

## جرّب بنفسك

1. أقرب 5 جيران لنقطة جديدة هم: حمرا، زرقا، حمرا، زرقا، حمرا. مع K = 5 التنبؤ هيبقى إيه؟ ومع K = 3 باستخدام أقرب 3 بس؟
2. في feature الـ range بتاعها من 0 لـ 1000 و feature تانية من 0 لـ 1. ليه الـ KNN هيتعب من غير scaling؟

## لينكات

- اللي قبله: [[04 - Supervised Learning with SVMs - عربي]]
- اللي بعده: [[06 - Bias, Variance, and Ensemble Models - عربي]]
