# دليل scikit-learn — اللي محتاجه قبل أول مشروع

ده مش شرح للمكتبة كلها، ده بس الجزء اللي هتستخدمه في مشروع الـ Regression الأول وفي كورس IBM لحد دلوقتي. اقراه مرة، وبعدين اشتغل على `sklearn_training.ipynb` اللي جنبه، وارجعله كل ما تقف في حاجة.

## الفكرة الأساسية: الـ estimator API

أي موديل في scikit-learn اسمه **estimator**، وكلهم بيشتغلوا بنفس الطريقة تقريباً:

```python
model.fit(X_train, y_train)   # التعلّم من داتا التدريب
y_pred = model.predict(X_test)  # التنبؤ على داتا جديدة
model.score(X_test, y_test)   # تقييم سريع (لـ Regression بيرجع R2)
```

يعني لو عرفت تشغّل موديل واحد، عرفت تشغّلهم كلهم تقريباً. اللي بيتغير هو اسم الكلاس والـ parameters بتاعته.

### أشكال X و y

- `X` دايماً جدول ثنائي الأبعاد: الشكل `(n_samples, n_features)` — كل صف مثال، وكل عمود feature.
- `y` دايماً عمود واحد: الشكل `(n_samples,)` — قيمة الـ target لكل مثال.

```python
X.shape  # (1200, 5)  -> 1200 مثال، 5 features
y.shape  # (1200,)    -> 1200 قيمة
```

لو `X` عندك عمود واحد بس من pandas، لازم يفضل جدول مش Series:

```python
X = df[["frequency_hz"]]   # قوسين مربعين مرتين = DataFrame
X = df["frequency_hz"]     # قوس واحد = Series، وsklearn هيشتكي
```

## الـ workflow كله في صورة واحدة

1. **Load** — اقرا الداتا وافصل `X` عن `y`.
2. **Split** — قسّم train و test قبل أي حاجة تانية.
3. **Fit** — درّب الموديل على الـ train بس.
4. **Predict** — اتنبأ على الـ test.
5. **Evaluate** — قارن التنبؤات بالقيم الحقيقية بـ metrics مناسبة.

القاعدة الذهبية: **الـ test set مبتتلمسش غير في الآخر.** أي قرار بتاخده (اختيار موديل، ضبط parameter، scaling) بيتبني على الـ train بس، وإلا التقييم الأخير بيبقى كدب على نفسك.

## train_test_split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

- `test_size=0.2` يعني 20% من الداتا للاختبار و80% للتدريب.
- الدالة بتعمل **shuffle** للداتا قبل التقسيم افتراضياً، وده مهم عشان ترتيب الصفوف في الملف ميبوظش التقسيم (مثلاً لو الداتا مترتبة حسب قيمة معينة، الـ test هيبقى شريحة مش ممثلة).
- `random_state=42` بيخلي الـ shuffle ثابت كل مرة تشغّل فيها الكود، فنتايجك تبقى قابلة للتكرار والمقارنة. الرقم نفسه مش مهم، المهم تثبّته.

## الموديلات اللي هتستخدمها

### LinearRegression

أبسط موديل: بيرسم خط (أو مستوى) مستقيم يقرّب العلاقة بين الـ features والـ target، وبيتعلم معامل (coefficient) لكل feature.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
print(model.coef_)       # معامل كل feature
print(model.intercept_)  # الثابت
```

معامل كبير موجب معناه إن الـ feature ده لما يزيد، التنبؤ بيزيد — بس خلي بالك: مقارنة حجم المعاملات ببعض مش عادلة لو الـ features بمقاييس مختلفة (واحد بالآلاف وواحد بأجزاء من المية). عشان كده الـ scaling بييجي قبل المقارنة دي.

### PolynomialFeatures

لو العلاقة مش خط مستقيم، `PolynomialFeatures` بيصنع features جديدة من القديمة: مربعاتها وحاصل ضربها في بعض. بـ `degree=2` و3 features أصلية، بيطلع 9 features (الأصلية + مربعاتها + ضرب كل اتنين). بعدها `LinearRegression` عادي بيشتغل عليهم، فالموديل يقدر يرسم منحنى.

```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
```

لاحظ الفرق: `fit_transform` على الـ train (بيتعلم شكل التحويل ويطبقه)، و`transform` بس على الـ test (بيطبق نفس التحويل). الدرجة الأعلى مش دايماً أحسن: درجة عالية على داتا قليلة = overfitting، الموديل بيحفظ الـ train ويفشل على الجديد.

### Ridge و Lasso (Regularization)

الاتنين Linear Regression مع عقاب على كبر المعاملات، عشان الموديل ميعتمدش بعنف على feature واحد ويعمل overfitting. قوة العقاب اسمها `alpha`:

- `alpha` صغيرة: قريب من Linear Regression العادي.
- `alpha` كبيرة: معاملات أصغر وموديل أبسط، وممكن يبقى أبسط من اللازم (underfitting).

الفرق بينهم: **Ridge** بيصغّر المعاملات بس مبيصفرهاش. **Lasso** بيقدر يصفّر معاملات features خالص، فبيعمل اختيار features ضمني.

```python
from sklearn.linear_model import Ridge, Lasso

ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1, max_iter=10000)
```

`alpha` مش بتتخمن، بتتجرب كذا قيمة وتختار الأحسن بـ cross-validation (تحت). وخلي بالك إن الـ regularization حساس لمقياس الـ features، فالـ scaling قبله شبه إلزامي.

## StandardScaler و Pipeline

`StandardScaler` بيخلي كل feature متوسطه صفر وانحرافه المعياري واحد، فالـ features تبقى على مقياس واحد. ده مهم للـ regularization ولأي موديل بيعتمد على المسافات.

القاعدة اللي مفيهاش تفاوض: **الـ scaler بيتعملّه fit على الـ train بس.**

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # يتعلم المتوسط والانحراف من train
X_test_scaled = scaler.transform(X_test)        # يطبق نفس الأرقام على test
```

لو عملت fit على الداتا كلها قبل التقسيم، معلومات من الـ test اتسربت للتدريب (**data leakage**)، والتقييم هيطلع متفائل على الفاضي.

### Pipeline: الطريقة النضيفة

بدل ما تعمل الخطوات يدوياً وتغلط، `Pipeline` بيربطهم في سلسلة واحدة بتتعامل كأنها موديل واحد:

```python
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0)),
])
pipe.fit(X_train, y_train)      # scaler يتعلم من train، والموديل يتدرب
y_pred = pipe.predict(X_test)   # نفس الخطوات بتتطبق على test لوحدها
```

استخدم Pipeline دايماً لما يكون فيه خطوة preprocessing قبل الموديل. بيحميك من الـ leakage وبيخلي الكود أقصر.

## الـ Metrics: تقرأ النتيجة إزاي

لأي مثال، الخطأ هو الفرق بين الحقيقي والمتوقع: $e_i = y_i - \hat{y}_i$. الـ metrics بتجمع الأخطاء دي في رقم واحد بطرق مختلفة:

| Metric | القانون | بيقيس إيه |
|---|---|---|
| MAE | $\frac{1}{n}\sum |e_i|$ | متوسط حجم الخطأ بنفس وحدة الـ target |
| MSE | $\frac{1}{n}\sum e_i^2$ | متوسط مربع الخطأ، بيعاقب الأخطاء الكبيرة جامد |
| RMSE | $\sqrt{MSE}$ | زي MSE بس راجع لوحدة الـ target |
| R2 | $1 - \frac{\sum e_i^2}{\sum (y_i - \bar{y})^2}$ | نسبة تباين الـ target اللي الموديل فسرها |

إزاي تقراهم:

- **MAE** أسهل واحد يتفهم: "الموديل بيغلط في المتوسط بكذا وحدة". لو الـ target بالديسيبل، الـ MAE بالديسيبل.
- **RMSE** دايماً أكبر من أو يساوي MAE، وكل ما الفرق بينهم كبر، معناه فيه أخطاء كبيرة قليلة بتشد الرقم. قارنهم ببعض دايماً.
- **R2** بين سالب ما لا نهاية و1. قيمة 1 يعني تنبؤ كامل، وصفر يعني الموديل مش أحسن من إنك تتنبأ بمتوسط الـ target على طول، وسالب يعني أسوأ من المتوسط.
- مفيش metric واحد كفاية. في المشروع هتبلّغ **MAE وRMSE وR2 مع بعض** على الـ test set.

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
```

## cross_val_score: تقييم أصدق من تقسيمة واحدة

تقسيمة train/test واحدة ممكن تطلع محظوظة أو منحوسة. **Cross-validation** بيقسم الـ train نفسه لـ `cv` أجزاء (folds)، ويدرب ويختبر `cv` مرة، كل مرة جزء مختلف هو الاختبار، وبعدين ياخد المتوسط:

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
print(scores.mean(), scores.std())
```

المتوسط بيقولك الأداء المتوقع، والانحراف المعياري بيقولك الأداء ده ثابت ولا بيتهز. ده اللي هتستخدمه لما تقارن بين درجات polynomial أو قيم alpha، بدل ما تقارن على الـ test (اللي ممنوع تلمسه لحد الآخر).

ملحوظة: `scoring` للـ metrics اللي الأقل فيها أحسن بيبقى بالسالب، زي `scoring="neg_mean_absolute_error"`، فالرقم بيطلع سالب وكل ما قرب من الصفر كان أحسن.

## أخطاء المبتدئين المشهورة

1. **تقييم الموديل على الـ train.** الموديل شاف الداتا دي وهو بيتدرب، فالنتيجة متفائلة ومش دليل على حاجة. التقييم على test أو cross-validation بس.
2. **عمل fit للـ scaler على الداتا كلها.** ده leakage. الحل: Pipeline، أو fit على train وtransform على test.
3. **نسيان `random_state`.** كل تشغيلة بتقسيمة مختلفة ونتايج مختلفة، ومش هتعرف تقارن تجربتين. ثبّته من أول مرة.
4. **خلط أشكال X و y.** لو طلعلك خطأ فيه `shape` أو `1D` و`2D`، اطبع `X.shape` و`y.shape` الأول. `X` لازم `(n, features)` و`y` لازم `(n,)`.
5. **اختيار alpha أو degree على الـ test.** كده الـ test بقى جزء من التدريب. الاختيار بـ cross-validation على الـ train، والـ test مرة واحدة في الآخر.
6. **تصديق R2 عالي لوحده.** بص على MAE/RMSE بوحدة الـ target واسأل نفسك: الخطأ ده مقبول في الحقيقة ولا لا؟

## ملخص سريع قبل ما تبدأ المشروع

- Workflow ثابت: split، بعدين Pipeline فيه scaler وموديل، fit على train، تقييم على test مرة واحدة.
- المقارنات والاختيارات بـ cross-validation على الـ train.
- بلّغ MAE وRMSE وR2 مع بعض، وفسرهم بوحدة الـ target.
- ثبّت `random_state` في كل حاجة فيها عشوائية.

دلوقتي افتح `sklearn_training.ipynb` واشتغل التمارين بالترتيب. متبصش على الحلول غير بعد ما تحاول بنفسك.
