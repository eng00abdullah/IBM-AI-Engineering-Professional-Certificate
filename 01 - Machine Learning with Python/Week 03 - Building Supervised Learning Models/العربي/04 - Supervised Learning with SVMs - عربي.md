# الـ Supervised Learning with SVMs

الكورس: Machine Learning with Python — الأسبوع 3: Building Supervised Learning Models
الفيديو 4 من 6 (7 دقايق) — النسخة الإنجليزي: [[04 - Supervised Learning with SVMs]]

## الفكرة باختصار

الـ support vector machine (SVM) هو supervised algorithm للـ classification والـ regression. بيلاقي أحسن hyperplane — الـ decision boundary — اللي يفصل بين الـ classes في الـ feature space. الـ hyperplane بيتختار عشان يعظّم الـ margin، المسافة بين الـ hyperplane وأقرب نقط من كل class. النقط الأقرب دي اسمها support vectors، وهي اللي بتحدد الـ hyperplane.

## الـ margin والـ support vectors

خد مثال بسيط في بعدين فيه class اتنين، دواير ومثلثات. خطوط كتير ممكن تفصل بينهم، بس الـ SVM بيختار الخط اللي الـ margin بتاعه أكبر. والـ support vectors هم النقط الأقرب للـ hyperplane، ودول اللي مهمين:

- لو حرّكت support vector، الـ hyperplane هيتحرك.
- لو حرّكت أي نقطة تانية، مش هيحصل حاجة — طالما فضلت مش support vector والحل الأمثل متغيرش. لو حرّكتها لحد ما بقت support vector، الـ hyperplane ممكن يتحرك.

الـ margin هو اللي بيخلي الـ classifier قوي: margin واسع معناه إن النقط الجديدة عندها مساحة تقع على الناحية الصح.

الرسمة اللي تحت بتوضح الفكرة: الخط اللي في النص هو الـ hyperplane، والخطين المتقطعين بيحددوا الـ margin، والنقط اللي عليها دواير حمرا هي الـ support vectors.

![](../Charts/chart-svm-margin.png)

## الـ kernel trick

مشاكل حقيقية كتير مش linearly separable: مفيش خط مستقيم يقدر يفصل بين الـ classes. الحالة المشهورة هي الداتا على شكل دواير متحدة المركز، class في الدايرة اللي جوه و class في الحلقة اللي برّه.

الرسمة اللي تحت بتوضح المشكلة: مفيش خط مستقيم يقدر يفصل الدايرة اللي جوه عن الحلقة اللي برّه.

![](../Charts/chart-kernel.png)

الـ kernel trick بيحل ده عن طريق إنه يحوّل الداتا ضمنياً لمساحة أبعادها أعلى، وهناك بتبقى linearly separable. بنلاقي hyperplane هناك، ولما بنرجّعه للمساحة الأصلية بيبقى decision boundary غير خطي. والخدعة دي سريعة لأن التحويل نفسه مش بيتحسب صراحةً أبداً. أشهر الـ kernels: الـ linear kernel والـ polynomial kernel والـ radial basis function (RBF) kernel. والـ RBF هو الأشهر لأنه بيتعامل مع الحدود الـ non-linear المعقدة.

## الـ Hyperparameters: الـ C والـ gamma

- الـ C بيتحكم في التوازن بين تعظيم الـ margin وتقليل أخطاء التصنيف. الـ C الصغير بيسمح بـ margin أوسع بس ممكن يصنّف نقط غلط أكتر. والـ C الكبير بيحاول يصنّف كل حاجة صح، وده بيصغّر الـ margin وممكن يعمل overfit.
- الـ gamma بيستخدم مع الـ RBF kernel وبيحدد تأثير كل مثال تدريبي بيوصل لحد فين. الـ gamma الصغير معناه إن كل مثال بيأثر على مساحة واسعة، فالحدود بتبقى أنعم. والـ gamma الكبير معناه إن كل مثال بيأثر على الجيران بس، فالحدود بتبقى أعقد.

اختيار الـ C والـ gamma صح مهم جداً، وعادةً بيتعمل بالـ cross-validation أو الـ grid search.

## الـ soft margin

في الداتا الحقيقية الـ classes غالباً بتتداخل، فالفصل الكامل بيبقى مستحيل. الـ soft margin بيسمح ببعض التصنيفات الغلط مقابل margin أحسن بشكل عام وتعميم أحسن. بيستخدم slack variables بتسمح للنقط إنها تقع على الناحية الغلط من الـ margin أو حتى من الـ hyperplane، مع عقوبة على كل مخالفة. والـ C بيتحكم في العقوبة دي: الـ C الأعلى بيعاقب المخالفات أكتر وبيخلي الـ margin أشد، والـ C الأقل بيسمح بمخالفات أكتر مقابل margin أوسع.

## المميزات والعيوب

الـ SVMs بتشتغل كويس على الداتا اللي فيها features كتير زي تصنيف النصوص أو تمييز الصور، ولما عدد الـ samples قليل بالنسبة لعدد الـ features. على الجانب التاني، ممكن تبقى بطيئة على الـ datasets الكبيرة، وبتتعب مع الداتا اللي فيها noise أو classes متداخلة أوي، واختيار الـ kernel والـ hyperparameters المناسبين محتاج تظبيط دقيق.

## الكود (sklearn)

```python
from sklearn.svm import SVC

clf = SVC(kernel="rbf", C=1.0)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

الفيديو بيبني SVM classifier على dataset زي الأرقام المكتوبة بخط الإيد وبيقيّمه بالـ accuracy.

> [!tip]- تلميح
> الـ support vectors بس هم اللي بيحددوا مكان الـ hyperplane — أغلب الـ training data ممكن تتمسح والموديل هيفضل هو هو بالظبط، طالما مفيش نقطة تانية بقت support vector.

## جرّب بنفسك

1. ليه تحريك نقطة مش support vector مش بيغيّر الـ hyperplane بتاع الـ SVM؟
2. الداتا على شكل دايرتين متحدتي المركز. أنهي kernel تجرّب الأول، الـ linear ولا الـ RBF، وليه؟

## لينكات

- اللي قبله: [[03 - Regression Trees - عربي]]
- اللي بعده: [[05 - Supervised Learning with KNN - عربي]]
