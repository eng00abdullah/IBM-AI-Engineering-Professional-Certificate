# الـ Cross-Validation and Advanced Model Validation Techniques

الكورس: Machine Learning with Python — الأسبوع 5: Evaluating and Validating Machine Learning Models
الفيديو 4 من 6 (6 دقايق) — النسخة الإنجليزي: [[04 - Cross-Validation and Advanced Model Validation Techniques]]

## الفكرة باختصار

الـ model validation هو إنك تحسّن الموديل بتاعك — تظبط الـ hyperparameters بتاعته، وهي الإعدادات الاختيارية اللي بتأثر على تظبيطه — من غير ما تدمر قدرته يتنبأ كويس على داتا مشافهاش. الفخ: لو جرّبت hyperparameters مختلفة واخترت اللي أداؤه أحسن على الـ test data، فانت فعلياً ظبطت الموديل على الـ test data. هيعمل overfit ومش هيعمّم.

إنك تشيك على الأداء على الـ test data قبل ما تخلص تحسين اسمه data snooping، وهو شكل من أشكال الـ data leakage. الحل إنك تفصل التظبيط عن التقييم النهائي: ظبط على داتا التدريب والـ validation، والمس الـ test set مرة واحدة بس في الآخر خالص.

## التقسيم الثلاثي

قسّم الداتا لثلاثة أجزاء على الأقل:

- الـ training set: بيدرّب الموديل، بما فيه تحسين الـ hyperparameters.
- الـ validation set(s): أجزاء من داتا التدريب بتستخدمها أثناء التحسين عشان تقيس الأداء.
- الـ test set: داتا مشافهاش محجوزة للتقييم النهائي، بعد ما التدريب والـ validation يخلصوا.

الخوارزمية الأساسية: قسّم لداتا تدريب واختبار؛ قسّم داتا التدريب كمان لـ training set وvalidation set؛ درّب على الـ training set وقيس على الـ validation set بشكل متكرر عشان تحسّن الـ hyperparameters؛ وبعدين قيّم أحسن موديل مرة واحدة على الـ test data اللي مشافهاش خالص. كده عندك موديل validated وتقدير صادق هيعمّم إزاي على داتا جديدة.

## مشاكل الـ validation set الواحدة

- الموديل ممكن يعمل overfit على الـ validation set المحددة دي.
- لو الموديل محتاج داتا تدريب كتير، هيفضل قليل للـ validation والاختبار، فالأجزاء ممكن ما تمثلش المجتمع.
- الأداء ممكن ما يبقاش مستقر عبر validation sets مختلفة.

## الـ K-fold cross-validation

قسّم الداتا لـ K folds متساوية الحجم. لكل مجموعة hyperparameters مرشحة ولكل fold: درّب على الـ K-1 folds الباقيين، اختبر على الـ fold المختارة، وخزّن الـ score. اجمع الـ scores على كل الـ folds واختار الـ hyperparameters صاحبة أحسن مجموع. عادة K من 5 لـ 10.

كل نقطة داتا بتستخدم في التدريب والـ validation، وده بيزود استغلال الداتا جداً. تغيير الـ validation fold بيقلل الـ overfitting (بينعّم غرائب جزء واحد مختار) وبيدي تقدير أقوى لقدرة التعميم.

خمس جولات من 5-fold CV — كل fold بياخد دوره كـ validation set:

![](../Charts/chart-kfold.png)

## الـ classes غير المتوازنة والـ targets المنحرفة

في الـ classification لما يكون عندك مشاهدات كتير في class وقليل جداً في التاني، استخدم stratified cross-validation: بيحافظ على توزيع الـ classes في كل fold، وبيمنع التقييم المتحيز.

النظير في الـ regression هو target منحرف جداً. موديلات كتير بتفترض إن الـ target موزع طبيعي تقريباً، فحوّله الأول — log أو Box-Cox — عشان تقلل الانحراف، وبعدين ظبط على الـ target المحوّل. في histograms الفيديو، الـ target المنحرف عنده قيم قليلة كتير وديل طويل؛ التحويلين بيخلوا التوزيع متماثل أكتر بكتير، والـ linear regression بيظبط النسخ المحوّلة أحسن.

Target منحرف قبل وبعد تحويلات Box-Cox والـ log:

![](../Charts/chart-skewed-target.png)

## الكود (sklearn)

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

scores = cross_val_score(model, X, y, cv=5)
print(scores.mean(), scores.std())

# classification غير متوازن: حافظ على نسب الـ classes في كل fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=skf)
```

> [!tip]- تلميح
> الـ test set امتحان لمرة واحدة. كل بصّة عليه أثناء التظبيط بتحوّله لداتا تدريب وبتنفخ الـ score بتاعك. ظبط بالـ cross-validation، وبعدين قيّم مرة واحدة.

## جرّب بنفسك

1. ظبطت 50 تركيبة hyperparameters وبلّغت بأحسن test accuracy. ليه الرقم ده متفائل، وكان المفروض تعمل إيه بدل كده؟
2. الـ classes بتاعتك متقسمة 95/5. إيه اللي بيبوظ مع الـ K-fold العادي، وأنهي نسخة بتصلحه؟

## لينكات

- اللي قبله: [[03 - Evaluating Unsupervised Learning Models Heuristics and Techniques - عربي]]
- اللي بعده: [[05 - Regularization in Regression and Classification - عربي]]
