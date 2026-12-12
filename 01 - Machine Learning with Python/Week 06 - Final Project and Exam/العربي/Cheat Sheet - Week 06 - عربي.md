# Cheat Sheet - Week 06: مراجعة الكورس كله (الامتحان النهائي)

## أول قرار: دي مشكلة نوعها إيه؟

ابدأ من المشكلة والداتا، مش من خوارزمية مفضلة:

![](../Charts/chart-model-selection.png)

- Labels + target مستمر = regression. Labels + target فئوي = classification. مفيش labels = clustering أو dimension reduction.
- اختيار التقنية بيعتمد على المشكلة ونوع الداتا والموارد المتاحة والنتيجة المطلوبة.

## الأسبوع 1 - Introduction to Machine Learning

- الـ ML جزء من الـ AI: الخوارزميات بتتعلم أنماط من الداتا وبتتحسن مع الخبرة.
- Supervised: داتا معلّمة (regression وclassification). Unsupervised: مفيش labels (clustering وdimension reduction). وكمان semi-supervised وreinforcement learning.
- الـ train-test split من أول يوم: أوعى تحكم على موديل بداتا اتدرب عليها.
- Workflow الـ scikit-learn: ‏`fit` على التدريب، `predict` على داتا جديدة، `score` للتقييم.

## الأسبوع 2 - Linear and Logistic Regression

- Simple linear regression: ‏$\hat{y} = \theta_0 + \theta_1 x$. الـ multiple: features أكتر. الـ polynomial: قوى x بتتني الخط.
- الـ cost = MSE؛ الـ gradient descent بيحدّث الـ parameters لتحت؛ learning rate كبير زيادة بيتباعد، وصغير زيادة بيزحف.
- الـ feature scaling (z-score) بيخلي الـ gradient descent يتقارب بسرعة وبعدل.
- Logistic regression: الـ sigmoid بيضغط الناتج لاحتمال بين 0 و1؛ حد القرار عند 0.5. هو classifier رغم الاسم.
- الـ log loss بيعاقب التنبؤات الغلط الواثقة بشدة؛ الـ accuracy لوحدها مش هدف التدريب.

## الأسبوع 3 - صندوق أدوات الـ supervised

| الخوارزمية | النوع | امتى تلجألها | خد بالك |
|---|---|---|---|
| Logistic regression | Classification | Baseline سريع، احتمالات، حد خطي | بيتعب مع الأنماط غير الخطية |
| KNN | الاتنين | بسيط، مفيش مرحلة تدريب، أنماط محلية | محتاج scaling؛ تنبؤ بطيء؛ اختار K بالـ validation |
| SVM | الاتنين | هامش واضح، داتا متوسطة، غير خطي بالـ kernels | محتاج scaling؛ حساس لـ C وgamma |
| Decision tree | الاتنين | قواعد قابلة للتفسير، أنواع features مختلطة | بيـ overfit بسهولة؛ حدّد العمق |
| Random forest | الاتنين | افتراضي قوي، بيتعامل مع التفاعلات | أقل قابلية للتفسير، موديل أكبر |
| XGBoost | الاتنين | أعلى أداء على الداتا الجدولية | hyperparameters أكتر للتظبيط |

- Bias-variance: bias عالي = underfitting (بسيط زيادة)، variance عالي = overfitting (بيحفظ الضوضاء). الـ ensembles (bagging وboosting) بتقلل الـ variance والخطأ.
- Regression tree: بيقسّم لتعظيم الـ information gain، والأوراق بتتنبأ بمتوسطات. أوراق شجرة الـ classification بتسند فئات.

## الأسبوع 4 - موديلات الـ unsupervised

| الخوارزمية | الشغلانة | الـ parameter الأساسي | ملاحظات |
|---|---|---|---|
| K-means | Clustering | K (طريقة الـ elbow) | Clusters كروية؛ حساس للتهيئة والـ scale |
| DBSCAN / HDBSCAN | Clustering | eps وmin_samples | بيلاقي أشكال غريبة، وبيعلم الضوضاء؛ مش محتاج K |
| Hierarchical | Clustering | عدد الـ clusters / المسافة | الـ dendrogram بيبين بنية الدمج |
| PCA | Dimension reduction | n_components | خطي؛ الـ explained variance ratio بيقولك احتفظت بإيه |
| t-SNE / UMAP | تصور | Perplexity / neighbors | رسوم ممتازة، المسافات مش حرفية؛ مش لتغذية الموديلات على عماك |

- الـ clustering والـ dimension reduction والـ feature engineering بيكمّلوا بعض: قلّل عشان تصوّر، جمّع عشان تقسّم، هندس عشان تحسّن.

## الأسبوع 5 - التقييم والـ validation

- Classification: الـ confusion matrix الأول. Precision = TP/(TP+FP) لما الإنذارات الكاذبة غالية؛ recall = TP/(TP+FN) لما الفوات غالي؛ F1 = الوسط التوافقي لما الاتنين مهمين. الـ accuracy بتكدب على الداتا غير المتوازنة.
- Regression: ‏MAE (معاملة متساوية)، MSE (بيعاقب الأخطاء الكبيرة)، RMSE (بوحدات الـ target)، R2 (1 كامل، 0 = التنبؤ بالمتوسط، سالب = أسوأ من المتوسط).
- Unsupervised: ‏silhouette (من -1 لـ 1، الأعلى أحسن)، Davies-Bouldin (الأقل أحسن)، explained variance للـ PCA.
- Validation: ظبط الـ hyperparameters بالـ cross-validation (K-fold، ‏K من 5 لـ 10؛ stratified للفئات غير المتوازنة). الـ test set بيتمس مرة واحدة، في الآخر.
- Regularization: ‏Ridge = L2 (بيقلّص)، Lasso = L1 (بيصفّر معاملات = اختيار features). في sklearn القوة اسمها `alpha` وبتتختار بالـ CV.
- Data leakage / snooping: أي معلومة من المستقبل أو الـ test set في التدريب (إحصائيات عامة، scaling قبل التقسيم، فحص scores الـ test أثناء التظبيط) بتنفخ الـ scores وبتفشل في الـ production. الـ pipelines بتظبط الـ preprocessing لكل training fold.

## الأسبوع 6 - تجميع كل حاجة

- الـ pipeline الكامل: داتا -> preprocessing -> تقسيم -> تدريب -> validation/تظبيط -> test مرة واحدة -> نشر، وبعدين كرّر من أخطاء الـ validation.
- كود المراجعة (`week06_code.py`) بيقارن logistic regression وKNN وSVM وrandom forest بـ 5-fold CV (SVM كسب: 0.9622)، وبيظبط الفائز بـ GridSearchCV، وبيبلّغ score اختبار واحد بأمانة (0.9667).

## فخاخ امتحان تفتكرها

- Logistic regression هو classification، مش regression.
- Regression قدام classification بيتحسم بنوع الـ target، مش اسم الخوارزمية (KNN وSVM والأشجار بيعملوا الاتنين).
- الـ scaling مهم لـ KNN وSVM والـ gradient descent والـ regularization؛ الأشجار مش محتاجاه.
- Score تدريب عالي + score اختبار واطي = overfitting (variance عالي). الاتنين واطيين = underfitting (bias عالي).
- اختيار الـ hyperparameters بـ score الـ test هو data snooping، حتى لو عمرك ما درّبت على الـ test set.
- الـ inertia دايماً بينزل كل ما K يكبر، فمش بيقدر يختار K لوحده؛ استخدم الـ elbow أو الـ silhouette.

## لينكات

- [[01 - Course Wrap-up - عربي]]
- [[Practice Questions - Week 06 - عربي]]
