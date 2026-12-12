# Cheat Sheet - Week 05: Evaluating and Validating Machine Learning Models

## الـ train-test split

- أوعى تدرّب على الداتا كلها. الـ training set من 70 لـ 80% للتظبيط، والـ test set محجوز لتقدير التعميم على داتا مشافهاش.
- التقييم بيقارن التنبؤات بالـ ground truth labels، أثناء التدريب (تحسين metric) وبعده (تقدير التعميم).

## Metrics الـ classification

- الـ confusion matrix: الـ true labels على محور y، والـ predicted على محور x. الـ TP والـ TN على الـ diagonal (صح)؛ FP = تنبأت positive وطلع negative؛ FN = تنبأت negative وطلع positive.
- الـ accuracy = الصح / الإجمالي. مثال النجاح والسقوط: 70%. الـ KNN على iris: 93%، diagonal سخن.
- الـ precision = TP / (TP + FP). راقبها لما الـ false positives مكلفة (توصيات الأفلام).
- الـ recall = TP / (TP + FN). مثال النجاح والسقوط: 4/7 = 57.1%. راقبها لما تفويت الـ positives مكلف (الطب، الـ false negatives).
- الـ F1 = 2 * precision * recall / (precision + recall)، المتوسط التوافقي. استخدمه لما الاتنين مهمين زي بعض.
- الـ weighted average: metrics الـ classes موزونة بالـ support (حجم الـ class). الـ setosa جابت 1.0 في كل الـ metrics.
- الـ accuracy بتكذب مع الداتا غير المتوازنة؛ بص على الـ confusion matrix والـ precision والـ recall لكل class.

## Metrics الـ regression

- الخطأ = المتوقع - الحقيقي، لكل نقطة.
- الـ MAE = متوسط الخطأ المطلق. بيعامل كل الأخطاء زي بعض.
- الـ MSE = متوسط مربع الخطأ. بيعاقب الأخطاء الكبيرة جامد.
- الـ RMSE = جذر الـ MSE. بنفس وحدات الـ target، الأسهل في التفسير.
- الـ R2 = الـ explained variance / الـ total variance. 1 = مثالي، 0 = التنبؤ دايماً بالمتوسط، والسالب = أسوأ من المتوسط. سهل تشرحه ("بيشرح 85% من التغير") بس بيفترض خطية؛ ممكن يضلّل مع الموديلات غير الخطية.
- مفيش metric واحد كفاية: ارسم الحقيقي قدام المتوقع.
- تحويل target منحرف (log-normal) بـ Box-Cox أو log بيحسّن الـ R2 وكل metrics الخطأ.

## تقييم الـ unsupervised models

- مفيش labels، فالتقييم جزئياً ذاتي. ادمج internal metrics وexternal metrics وفحوص stability وvisualization وخبرة المجال.
- Internal: الـ silhouette score (من -1 لـ 1، الأعلى أحسن؛ cohesion قدام separation)، الـ Davies-Bouldin index (الأقل أحسن)، الـ inertia (الأقل = أكثف، بس دايماً بينزل مع clusters أكتر).
- Blobs الفيديو: كثيفة ومنفصلة -> silhouette 0.84 وDavies-Bouldin 0.22. منتشرة -> silhouette 0.58 (كام coefficient سالب = تصنيفات غلط محتملة) وDavies-Bouldin 0.6.
- External (محتاجة true labels): الـ adjusted Rand index (من -1 لـ 1؛ 1 مثالي، 0 عشوائي)، الـ normalized mutual information (من 0 لـ 1)، الـ Fowlkes-Mallows (المتوسط الهندسي للـ precision والـ recall على الأزواج).
- الـ dimensionality reduction: الـ explained variance ratio ومنحنى الـ cumulative (في PCA)، الـ reconstruction error (الأقل أحسن)، الـ neighborhood preservation (في t-SNE وUMAP). الـ iris: الـ PC1 تقريباً بيفصل الأنواع؛ أول اتنين components فيهم معظم الـ variance.

## الـ cross-validation والـ validation

- الـ hyperparameters = إعدادات موديل اختيارية. اختيار اللي أداؤه أحسن على الـ test set = تظبيط على الـ test set = overfitting.
- الـ data snooping: تشيك على أداء الاختبار قبل ما تخلص تحسين. شكل من أشكال الـ data leakage.
- التقسيم الثلاثي: training set (تظبيط وتدريب)، validation set(s) (قياس أثناء التظبيط)، test set (تقييم نهائي، بيتمس مرة واحدة).
- مشاكل الـ validation set الواحدة: overfit عليها، ممكن ما تمثلش المجتمع، scores غير مستقرة.
- الـ K-fold CV (K من 5 لـ 10): درّب على K-1 folds، تحقق على الـ fold المحجوزة، دوّر، واجمع. كل نقطة بتستخدم في التدريب والـ validation؛ تقدير تعميم أقوى.
- الـ stratified CV للـ classes غير المتوازنة: بيحافظ على توزيع الـ classes في كل fold.
- Target regression منحرف: تحويل log أو Box-Cox قبل التظبيط.

## الـ regularization

- التكلفة الـ regularized = MSE + lambda * العقوبة. لامدا بتتحكم في قوة العقوبة؛ لامدا أكبر، coefficients أصغر.
- الـ linear regression: مفيش عقوبة، حساس للـ noise والـ outliers.
- الـ ridge: عقوبة L2، لامدا * مجموع مربعات الـ coefficients. بيصغّر، نادراً ما يصفّر.
- الـ lasso: عقوبة L1، لامدا * مجموع القيم المطلقة للـ coefficients. بيصفّر بعض الـ coefficients بالظبط = اختيار features، رائع مع الـ coefficients الـ sparse.
- المحاكاة (100 feature، 5 غير صفرية فعلاً): الـ lasso الأحسن في كل السيناريوهات؛ الـ linear كويس عند SNR عالي ووحش عند SNR واطي (بيعدّي الأصفار، إشارات غلط)؛ الـ ridge ثابت في كل الحالات. SNR واطي: الـ lasso والـ ridge كسبانين واضحين.
- مقارنة اختبار الفيديو (تدريب 70%): MSE الـ lasso أصغر بحوالي 30 مرة من الـ ridge والـ linear.
- في sklearn لامدا اسمها alpha؛ اختارها بالـ cross-validation.

## الـ data leakage والمزالق

- الـ leakage: داتا التدريب فيها معلومات مش متاحة وقت التنبؤ (زي feature = متوسط سعر كل البيوت). الـ test set ملوث هو كمان، فالـ production بس اللي بيكشفه.
- التخفيف: مفيش إحصائيات عامة من الـ dataset كلها؛ خلي train وvalidation وtest منفصلين؛ كل feature لازم يوجد وقت التنبؤ؛ ظبط الـ pipelines لكل training fold جوه الـ CV؛ time-series split للداتا الزمنية (التدريب دايماً يسبق الاختبار).
- النمط الآمن: قسّم الأول، Pipeline(scaler, PCA, KNN) جوه GridSearchCV، قيّم مرة واحدة على test محجوز.
- مزالق الـ feature importance: الـ features المترابطة بتتقاسم الأهمية؛ الداتا غير المقيّسة بتشوّه الترتيب؛ الارتباط مش سببية؛ التفاعلات بتتفوّت أو بتتقسم بين الـ features.
- مزالق تانية: داتا خام من غير feature engineering، metrics غلط أو مقروءة غلط، تجاهل عدم توازن الـ classes، ثقة عمياء في AutoML، سيناريوهات what-if على features غير سببية.

## مرجع sklearn السريع

```python
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold, GridSearchCV,
                                     TimeSeriesSplit)
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             r2_score, silhouette_score,
                             davies_bouldin_score, adjusted_rand_score)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline

Ridge(alpha=10.0)        # alpha = lambda
Lasso(alpha=0.3)         # بيصفّر coefficients
cross_val_score(model, X, y, cv=5)
GridSearchCV(pipe, grid, cv=5)   # الـ pipeline بيتظبط لكل fold: مفيش leakage
```

## لينكات

- [[01 - Classification Metrics and Evaluation Techniques - عربي]]
- [[02 - Regression Metrics and Evaluation Techniques - عربي]]
- [[03 - Evaluating Unsupervised Learning Models Heuristics and Techniques - عربي]]
- [[04 - Cross-Validation and Advanced Model Validation Techniques - عربي]]
- [[05 - Regularization in Regression and Classification - عربي]]
- [[06 - Data Leakage and Other Pitfalls - عربي]]
