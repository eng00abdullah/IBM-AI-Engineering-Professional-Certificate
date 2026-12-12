# الـ Regression Metrics and Evaluation Techniques

الكورس: Machine Learning with Python — الأسبوع 5: Evaluating and Validating Machine Learning Models
الفيديو 2 من 6 (6 دقايق) — النسخة الإنجليزي: [[02 - Regression Metrics and Evaluation Techniques]]

## الفكرة باختصار

موديلات الـ regression بتتنبأ بقيم عددية مستمرة، زي درجات الامتحانات، وبتغلط في التنبؤ. تقييم موديل regression معناه إنك تقيس تنبؤاته $\hat{y}_i$ قريبة قد إيه من القيم الحقيقية $y_i$. في مثال الفيديو بتتنبأ بدرجة الامتحان النهائي من درجة الـ midterm: النقط الزرقا هي الدرجات اللي جبتها، والخط هو الـ regression المتظبط، والفجوات بين النقط والخط هي الأخطاء (المتوقع ناقص الحقيقي).

الأخطاء هي الفجوات الرأسية بين النقط والخط المتظبط:

![](../Charts/chart-regression-errors.png)

## الأربعة metrics

- الـ MAE (Mean Absolute Error): متوسط الفرق المطلق بين القيم المتظبطة والقيم المشاهدة.

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert
$$

- الـ MSE (Mean Squared Error): الفروق المربعة ومتوسطها (الفيديو بيقسم على عدد النقط ناقص عدد parameters الموديل). التربيع بيعاقب الأخطاء الكبيرة أكتر بكتير من الصغيرة.

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

- الـ RMSE (Root Mean Squared Error): الجذر التربيعي للـ MSE. مشهور لأنه بنفس وحدات الـ target variable، فتفسيره أسهل من الـ MSE.
- الـ R-squared ($R^2$، معامل التحديد): نسبة الـ variance في الـ target اللي الموديل بيشرحها. بيتراوح من 0 (تظبيط وحش) لـ 1 (مثالي). موديلات الواقع في النص؛ مفيش موديل مثالي.

## الـ R-squared بالتفصيل

الـ explained variance هو مجموع مربعات الفروق بين التنبؤات ومتوسط الـ target الحقيقي. والـ total variance ($\sigma^2$) بيقيس الـ target values منتشرة قد إيه حوالين متوسطها. الـ R-squared بيقارن الاتنين:

$$
R^2 = \frac{\text{explained variance}}{\text{total variance}} = 1 - \frac{\text{unexplained variance}}{\text{total variance}}
$$

- متنبئ مثالي ($\hat{y}_i = y_i$ لكل i): الـ explained variance بيساوي الـ total variance، والـ unexplained variance صفر، فالـ $R^2 = 1$.
- موديل بسيط بيتنبأ دايماً بالمتوسط: الـ explained variance صفر، فالـ $R^2 = 0$.
- $R^2$ سالب: الموديل أسوأ من مجرد التنبؤ بالمتوسط — الـ unexplained variance أكبر من الـ total variance.

الـ $R^2$ سهل تشرحه لناس مش تقنية ("الموديل بيشرح 85% من التغير في النتيجة")، بس هو بيفترض إن الـ target مرتبط خطياً بالـ features، فممكن يضلّل مع الموديلات غير الخطية.

## مفيش metric واحد كفاية

مفيش metric واحد بيديك قياس كويس عالمياً لجودة التظبيط — لازم تصوّر النتائج كمان. ارسم القيم الحقيقية قدام المتوقعة وشوف النقط لازقة في الخط قد إيه.

الفيديو بيظبط linear regression على target متسحوب من توزيع log-normal (أسي) في ثلاث نسخ: الـ target الأصلي، ونسخة Box-Cox transformed، ونسخة log transformed. كل تحويل بيقرّب الداتا أكتر من خط التظبيط، والـ metrics متفقة مع الصورة: الـ $R^2$ بيزيد بشكل ملحوظ والـ MAE والـ MSE والـ RMSE كلهم بيتحسنوا جداً.

نفس الفكرة على داتا متسحوبة — تحويل الـ target المنحرف بيحسّن التظبيط:

![](../Charts/chart-r2-transforms.png)

## الكود (sklearn)

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)

reg = LinearRegression().fit(X_train, y_train)
pred = reg.predict(X_test)
print("MAE ", mean_absolute_error(y_test, pred))
print("MSE ", mean_squared_error(y_test, pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, pred)))
print("R2  ", r2_score(y_test, pred))
```

> [!tip]- تلميح
> الـ MAE والـ RMSE بيجاوبوا على أسئلة مختلفة. الـ RMSE بيعاقب كام غلطة ضخمة؛ الـ MAE بيعامل كل الأخطاء زي بعض. لو الـ RMSE أكبر بكتير من الـ MAE، غالباً عندك outliers كبيرة في الأخطاء.

## جرّب بنفسك

1. الموديل بتاعك RMSE = 19.7 درجة. بكلام بسيط، ده بيقول إيه عن تنبؤاته؟
2. موديل جاب $R^2 = -0.2$ على الـ test set. أنهي baseline بسيط بيغلبه، وبفرق قد إيه بمقياس $R^2$؟

## لينكات

- اللي قبله: [[01 - Classification Metrics and Evaluation Techniques - عربي]]
- اللي بعده: [[03 - Evaluating Unsupervised Learning Models Heuristics and Techniques - عربي]]
