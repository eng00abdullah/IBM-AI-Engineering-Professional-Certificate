# الـ Data Leakage and Other Pitfalls

الكورس: Machine Learning with Python — الأسبوع 5: Evaluating and Validating Machine Learning Models
الفيديو 6 من 6 (8 دقايق) — النسخة الإنجليزي: [[06 - Data Leakage and Other Pitfalls]]

## الفكرة باختصار

الـ data leakage بيحصل لما داتا التدريب تحتوي معلومات مش هتكون متاحة في العالم الحقيقي وقت التنبؤ. الموديل بيبان كويس بشكل مضلّل أثناء التدريب والـ validation — وبما إن الـ test set فيه نفس المعلومات المسرّبة، التقييم مش بيكتشفها. بتكتشف بس في الـ production، لما الموديل يؤدي أسوأ مما وعدت بيه نتائج الاختبار.

مثال الفيديو: بتتنبأ بأسعار البيوت، فبتعمل feature من متوسط أسعار البيوت الفعلية على الـ dataset كلها. الموديل اتعلّم بداتا مسرّبة من المستقبل مش هيقدر يوصلها بعد النشر.

الـ leakage (إحصائيات من الداتا كلها) قدام التدفق الصحيح بتاع التظبيط على التدريب بس:

![](../Charts/chart-data-leakage.png)

الـ data snooping هو القريب من فيديو الـ cross-validation: عملية التدريب تحتوي معلومات عن الـ test set، أو الموديل يشوف داتا مش المفروض يوصلها — زي استخدام سعر سهم بكرة للتنبؤ بسعر النهاردة، أو عمل features على الـ dataset كلها. الـ data processing pipelines لازم تشتغل بشكل مستقل على داتا التدريب والاختبار.

## إزاي تخفف الـ leakage

- تجنّب features زي المتوسطات العامة أو أي إحصائيات مشتقة من الـ dataset كلها.
- خلي الـ training والـ validation والـ test sets منفصلين صح — مفيش تداخل ولا تلوث.
- اتأكد إن كل feature هيكون متاح فعلاً لما الموديل المنشور يعمل تنبؤات في العالم الحقيقي.
- نفّذ الـ cross-validation بحرص عشان الداتا ما تسرّبش عبر الـ folds. ظبط الـ pipeline لوحده على كل training fold وطبّق الـ pipeline المتظبط على الـ validation fold بتاعه.
- مع الداتا المعتمدة على الزمن، استخدم time-series split بدل الـ train-test split العشوائي: داتا التدريب لازم دايماً تسبق داتا الاختبار.

## النمط الآمن في الكود

مثال الفيديو: قسّم الأول، وبعدين ابني pipeline (scaler وPCA وKNN classifier)، وبعدين اعمل grid search للـ hyperparameters بالـ cross-validation — مع تمرير الـ pipeline نفسه للـ grid search، فبيتظبط لوحده على كل training fold وبيتطبق على الـ validation fold المطابق. بعد ما تلاقي أحسن parameters، قيّم مرة واحدة على الـ test set المحجوز عشان تقدير غير متحيز للأداء في الواقع.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
pipe = Pipeline([("scaler", StandardScaler()),
                 ("pca", PCA()),
                 ("knn", KNeighborsClassifier())])
grid = {"pca__n_components": [2, 5, 10], "knn__n_neighbors": [3, 5, 9]}
search = GridSearchCV(pipe, grid, cv=5).fit(X_train, y_train)
print(search.best_params_, search.score(X_test, y_test))
```

مع الداتا الزمنية، بدّل بـ `TimeSeriesSplit` ومرّره كـ `cv=tscv` للـ grid search. في الفيديو بيقسّم الداتا لأربعة folds محافظ على الترتيب الزمني: كل تقسيم بيدرّب على جزء من الماضي وبيتحقق على المستقبل، والـ training set بيكبر كل مرة.

الـ time-series split: نافذة التدريب بتكبر، والـ validation دايماً في المستقبل:

![](../Charts/chart-timeseries-split.png)

## مزالق الـ feature importance

- الـ features الزايدة والمترابطة جداً بتتقاسم الأهمية، فكل واحد بيبان أقل تأثيراً مما هو فعلاً. إنك تحتفظ بس بـ "الأهم" بشكل أعمى ممكن يدهور النتائج.
- حساسية الـ scale: خوارزميات زي linear regression مش بتحسب حساب scale الـ features طبيعياً، فالداتا غير المقيّسة بتشوّه ترتيب الأهمية.
- الارتباط مش سببية: feature مهم مش بالضرورة بيقود النتيجة.
- التفاعلات: بعض الموديلات بترتّب الـ features لوحدها وبتفوّت التأثيرات المشتركة. اتنين features يبانوا ملهمش لازمة لوحدهم للـ linear regression ممكن يبقوا أقوياء من خلال حاصل ضربهم؛ الـ random forest بيكتشف التفاعل ضمنياً وبيقسم الأهمية بينهم، مخبي إن حاصل الضرب هو المتغير الشارح الحقيقي.

## مزالق نمذجة تانية

- استخدام داتا خام من غير اختيار أو تحويل features — عمرك ما هتكتشف الموديل الأمثل.
- اختيار metric التقييم الغلط، أو تفسير الـ metrics غلط.
- تجاهل عدم توازن الـ classes، وده بيحيّز التنبؤات ناحية الـ majority class.
- الاعتماد الأعمى على AutoML: الأدوات قوية، بس لسه محتاج تفهم داتاك والموديل اللي بيبنوه.
- سيناريوهات what-if على features غير سببية: لو الموديل ناقصه features ليها تأثير سببي على الـ target، التنبؤات عن تغييرات افتراضية ممكن تكون مضلّلة جداً.

> [!tip]- تلميح
> Score اختبار يبان أحسن من إنه يكون حقيقي غالباً مش حقيقي. قبل ما تحتفل، اسأل عن كل feature: "هعرف القيمة دي في اللحظة اللي لازم أتنبأ فيها؟" لو الإجابة لأ، ده leakage.

## جرّب بنفسك

1. عملت standardization للـ dataset كلها، وبعدين قسّمت train وtest. ده leakage؟ وتصلحه إزاي بـ pipeline؟
2. موديل بيتنبأ بالـ churn باستخدام "الأيام من آخر تسجيل دخول" محسوبة في آخر الشهر، بس هيشتغل يومياً في الـ production. التسريب فين؟

## لينكات

- اللي قبله: [[05 - Regularization in Regression and Classification - عربي]]
