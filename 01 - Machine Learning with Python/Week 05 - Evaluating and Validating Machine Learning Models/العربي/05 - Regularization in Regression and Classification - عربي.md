# الـ Regularization in Regression and Classification

الكورس: Machine Learning with Python — الأسبوع 5: Evaluating and Validating Machine Learning Models
الفيديو 5 من 6 (7 دقايق) — النسخة الإنجليزي: [[05 - Regularization in Regression and Classification]]

## الفكرة باختصار

الـ regularization بيمنع الـ overfitting عن طريق تقييد الموديل أثناء التدريب — تحديداً، بقمع حجم الـ coefficients بتاعته. انت بتحسّن دالة تكلفة معدّلة:

$$
\text{regularized cost} = \text{mean squared error} + \lambda \times \text{penalty term}
$$

هنا $\lambda$ (لامدا) بيتحكم العقوبة بتتحسب بقوة قد إيه، والعقوبة بتقيس حجم الـ coefficients. لامدا أكبر يعني coefficients أصغر وموديل أبسط وأقل overfit.

## الـ linear والـ ridge والـ lasso

الـ linear regression العادي بيتنبأ بتركيبة خطية من الـ features، $\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n$، حيث أوزان $\theta$ هي الـ coefficients (مع ثابت 1 في مصفوفة الـ features للـ intercept $\theta_0$). هو بيقلل الـ MSE من غير أي عقوبة خالص.

الـ ridge والـ lasso نسخ regularized بيختلفوا بس في العقوبة:

- الـ ridge: عقوبة L2، مجموع مربعات الـ coefficients. بيصغّر الـ coefficients ناحية الصفر بس نادراً ما يوصلها لصفر بالظبط.

$$
\text{cost}_{\text{ridge}} = \text{MSE} + \lambda \sum_{j} \theta_j^2
$$

- الـ lasso: عقوبة L1، مجموع القيم المطلقة. يقدر يصغّر بعض الـ coefficients لصفر بالظبط، وده بيخليه أداة اختيار features — مفيد لما الـ coefficients تكون sparse (متغيرات قليلة بس اللي مهمة فعلاً) ولضغط الداتا.

$$
\text{cost}_{\text{lasso}} = \text{MSE} + \lambda \sum_{j} \lvert \theta_j \rvert
$$

كل ما لامدا تكبر، الـ coefficients بتصغر؛ مسارات الـ lasso بتوصل للصفر وبتفضل عنده، ومسارات الـ ridge بتقرب منه بس:

![](../Charts/chart-regularization-path.png)

## المحاكاة بتوري إيه

الفيديو بيحاكي 100 feature فيهم 5 coefficients بس غير صفرية فعلاً (sparse)، عند signal-to-noise ratio (SNR) عالي وواطي، وكمان coefficients غير sparse:

- SNR عالي، sparse: التلات طرق بيتنبأوا بالـ coefficients غير الصفرية كويس. الـ lasso بيلاقي الـ coefficients الصفرية بالظبط؛ الـ linear والـ ridge بيتعثروا شوية مع الأصفار، والـ linear أحسن شوية من الـ ridge.
- SNR واطي، sparse: الـ linear regression أداؤه وحش جداً — بيبالغ في تقدير الـ coefficients الحقيقية، وبيعدّي الأصفار، وبيدي coefficients سالبة كبيرة مكان ما المفروض تبقى صفر. الـ linear regression العادي حساس للداتا اللي فيها noise. الـ ridge والـ lasso بيتنبأوا بالـ coefficients غير الصفرية كويس زي بعض، بس الـ lasso أحسن بكتير في إيجاد الأصفار. حتى في الـ SNR الواطي، الـ lasso أداة اختيار features رائعة.
- غير sparse، SNR عالي: التلاتة كويسين، والـ ridge بيغلط شوية أكتر.
- غير sparse، SNR واطي: الـ linear وحش تاني، حتى بيطلع coefficients سالبة وكل الـ coefficients الحقيقية موجبة. الـ ridge بيتفوق شوية على الـ lasso في الـ coefficients غير الصفرية، بس الـ lasso لسه أحسن في الأصفار.

الـ coefficients الحقيقية الـ sparse (أسود) قدام اللي كل طريقة بتقدّره في SNR واطي:

![](../Charts/chart-coefficient-shrinkage.png)

في مقارنة الفيديو على الـ test set (اتدرب على 70% من الداتا، target فيه noise متوسط)، تنبؤات الـ lasso مركزة أكتر بكتير حوالين خط الـ 45 درجة المثالي، والـ MSE بتاعه أصغر بحوالي 30 مرة من الـ ridge والـ linear regression العادي. جدول الملخص: الـ lasso أداؤه الأحسن في كل السيناريوهات؛ الـ linear العادي كويس عند SNR عالي ووحش عند SNR واطي؛ الـ ridge بيحتفظ بتقييمه في كل الحالات؛ عند SNR واطي، الـ lasso والـ ridge هما الكسبانين الواضحين.

## الكود (sklearn)

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

for name, model in [("linear", LinearRegression()),
                    ("ridge", Ridge(alpha=10.0)),      # alpha = lambda
                    ("lasso", Lasso(alpha=0.3, max_iter=5000))]:
    model.fit(X_train, y_train)
    print(name, mean_squared_error(y_test, model.predict(X_test)))
```

في sklearn، لامدا اسمها `alpha`. اختارها بالـ cross-validation (الفيديو اللي قبله)، مش بالبص على الـ test set.

> [!tip]- تلميح
> إن الـ lasso يصفّر coefficient ده قرار اختيار feature، مش دليل إن الـ feature ملوش لازمة — مع features مترابطة، الـ lasso بيميل يحتفظ بواحد ويسيب الباقي. اتأكد من الاستقرار عبر الـ folds قبل ما تمسح أعمدة نهائياً.

## جرّب بنفسك

1. ليه الـ lasso يقدر يخلي الـ coefficients صفر بالظبط بينما الـ ridge بيصغّرها بس؟ (فكر في شكل عقوبة L1 قدام L2 حوالين الصفر.)
2. لامدا ضخمة. الموديل بيتنبأ بإيه، وإيه اللي بيحصل لخطأ التدريب والاختبار؟

## لينكات

- اللي قبله: [[04 - Cross-Validation and Advanced Model Validation Techniques - عربي]]
- اللي بعده: [[06 - Data Leakage and Other Pitfalls - عربي]]
