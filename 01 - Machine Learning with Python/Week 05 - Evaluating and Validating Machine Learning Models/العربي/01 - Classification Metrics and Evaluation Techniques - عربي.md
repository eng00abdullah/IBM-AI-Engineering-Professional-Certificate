# الـ Classification Metrics and Evaluation Techniques

الكورس: Machine Learning with Python — الأسبوع 5: Evaluating and Validating Machine Learning Models
الفيديو 1 من 6 (7 دقايق) — النسخة الإنجليزي: [[01 - Classification Metrics and Evaluation Techniques]]

## الفكرة باختصار

تقييم الـ supervised model معناه إنك تشوف هو بيتنبأ كويس قد إيه على داتا مشافهاش قبل كده. بتقارن تنبؤات الموديل بالـ ground truth labels، سواء أثناء التدريب (الموديل بيحسّن metric معين) أو بعده (عشان تقدّر هيعمّم إزاي على داتا جديدة). أوعى تدّي الموديل الداتا كلها: سيب جزء على جنب للاختبار.

## الـ train-test split

قسّم الـ dataset لجزئين:

- الـ training set: حوالي 70 لـ 80 في المية من الداتا، وده اللي الموديل بيتدرب عليه.
- الـ test set: الباقي، وده اللي بتقيّم عليه الموديل هيعمّم إزاي على داتا جديدة مشافهاش.

في الـ classification الموديل بيتنبأ بـ categorical labels، والـ metrics اللي جاية بتقيس التنبؤات دي مطابقة للـ labels الحقيقية قد إيه.

## الـ accuracy والـ confusion matrix

الـ accuracy هي نسبة التنبؤات الصح من إجمالي التنبؤات:

$$
\text{accuracy} = \frac{\text{correct predictions}}{\text{all predictions}}
$$

في مثال الفيديو "هنجح ولا هسقط في امتحان البيولوجي؟" (الناجح أخضر، الساقط أحمر، والغلطات متعلمة بالرمادي)، الموديل جاب accuracy 70%.

الـ confusion matrix بيقسّم النتيجة class بـ class. الـ true labels على محور y، والـ predicted labels على محور x، والخانات بتعدّ الـ true positives (TP) والـ true negatives (TN) والـ false positives (FP) والـ false negatives (FN). في مثال النجاح والسقوط: TP يعني تنبأت بنجاح ونجح فعلاً؛ TN يعني تنبأت بسقوط وسقط فعلاً؛ FP يعني تنبأت بنجاح بس سقط في الحقيقة؛ FN يعني تنبأت بسقوط بس نجح في الحقيقة.

الـ confusion matrix بتاع مثال النجاح والسقوط ورا الـ accuracy الـ 70% (الـ recall = 4/7):

![](../Charts/chart-confusion-matrix.png)

الفيديو كمان بيعرض KNN classifier على داتا الـ iris بـ accuracy 93%. الـ confusion matrix بتاعه مرسوم heat map (بنفسجي = أعداد قليلة، أصفر = أعداد كبيرة)، والـ diagonal — التنبؤات اللي الـ classifier جابها صح — سخن، وده اللي انت عاوزه. مثلاً عمود التنبؤ بـ setosa بيوريك كام واحد من التنبؤات دي كان المفروض يبقى setosa أو versicolor أو virginica في الحقيقة.

## الـ precision والـ recall والـ F1

الـ precision هي نسبة الـ positives اللي تنبأت بيهم وطلعوا positives فعلاً:

$$
\text{precision} = \frac{TP}{TP + FP}
$$

الـ precision أهم لما الـ false positive مكلف. مثال الفيديو: محرك توصيات أفلام، ترويج فيلم بيكلف فلوس — إنك توصي بفيلم المستخدم مش مهتم بيه (false positive) دي تكلفة من غير أي فايدة.

الـ recall هي نسبة الـ positives الحقيقيين اللي الموديل لقاهم صح:

$$
\text{recall} = \frac{TP}{TP + FN}
$$

في مثال النجاح والسقوط الموديل جاب 4 من الـ 7 اللي نجحوا فعلاً، فالـ recall = 4/7 = 57.1%. الـ recall أهم لما تكلفة إنك تفوّت positive عالية — في الطب مثلاً الـ false negatives (إنك تفوّت مريض) خطيرة.

مش دايماً تقدر تحسّن الاتنين مع بعض. تحريك الـ decision threshold بيبدّل واحد بالتاني:

![](../Charts/chart-precision-recall-tradeoff.png)

لما الـ precision والـ recall مهمين زي بعض — زي إنك تعالج مرضى صنفتهم غلط إنهم عيّانين — استخدم الـ F1 score، وهو المتوسط التوافقي (المتوازن) بتاع الاتنين:

$$
F_1 = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

في الـ KNN بتاع الـ iris، الـ setosa جابت 1 كاملة في الـ precision والـ recall والـ F1. جدول الملخص كمان فيه weighted average، وده بيوزن metric كل class بالـ support بتاعه (عدد الورود في الـ class ده).

## الكود (sklearn)

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
pred = clf.predict(X_test)
print(confusion_matrix(y_test, pred))
print(accuracy_score(y_test, pred), precision_score(y_test, pred),
      recall_score(y_test, pred), f1_score(y_test, pred))
```

> [!tip]- تلميح
> الـ accuracy لوحدها ممكن تكذب مع الداتا غير المتوازنة: لو 90% من الحالات negative، إنك تتنبأ بـ "negative" على طول هيديك accuracy 90% والـ recall صفر. دايماً بص على الـ confusion matrix وعلى الـ precision والـ recall للـ class اللي يهمك.

## جرّب بنفسك

1. موديل عنده TP = 40 و FP = 10 و FN = 20 و TN = 30. احسب الـ accuracy والـ precision والـ recall والـ F1 بإيدك.
2. في فلتر spam، إيه اللي بيوجع أكتر: false positive ولا false negative؟ وهتراقب أنهي metric؟

## لينكات

- اللي بعده: [[02 - Regression Metrics and Evaluation Techniques - عربي]]
