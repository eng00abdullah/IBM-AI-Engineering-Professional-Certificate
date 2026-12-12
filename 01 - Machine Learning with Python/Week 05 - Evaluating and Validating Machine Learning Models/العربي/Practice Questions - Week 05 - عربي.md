# Practice Questions - Week 05

جاوب على كل سؤال الأول، وبعدين افتح الإجابة المطوية عشان تتأكد بنفسك.

## 1. ليه تقسّم الداتا لـ training set وtest set بدل ما تدرّب على كل حاجة، وإيه النسب المعتادة؟

> [!note]- الإجابة
> التدريب على كل حاجة مش بيسيب داتا مشافهاش الموديل عشان تقدّر هيعمّم إزاي. الـ training set حوالي 70 لـ 80 في المية من الداتا وبيستخدم لتظبيط الموديل؛ والـ test set محجوز لتقييم التنبؤات قدام الـ ground truth على داتا الموديل مشافهاش أبداً.

## 2. في مثال النجاح والسقوط الموديل جاب 4 من الـ 7 حالات نجاح الحقيقية صح، بـ accuracy إجمالية 70%. الـ recall كام، والـ confusion matrix بيضيف إيه فوق الـ accuracy؟

> [!note]- الإجابة
> الـ recall = TP / (TP + FN) = 4/7 = 57.1%. الـ confusion matrix بيقسّم النتائج حسب الـ class (TP وTN وFP وFN)، وبيوريك بالظبط الموديل بيغلط في إيه، بينما الـ accuracy رقم واحد ممكن يخبي الغلطات — خصوصاً مع الداتا غير المتوازنة.

## 3. محرك توصيات أفلام بيدفع عشان يروّج كل فيلم موصى بيه. ومستشفى بيفحص مرضى لمرض خطير. أنهي يدي أولوية للـ precision وأنهي للـ recall، وليه؟

> [!note]- الإجابة
> محرك التوصيات يدي أولوية للـ precision: الـ false positive (توصية بفيلم المستخدم مش عاوزه) تكلفة من غير فايدة. المستشفى يدي أولوية للـ recall: الـ false negative (تفويت مريض) هو الغلطة الخطيرة عالية تكلفة الفرصة.

## 4. إمتى الـ F1 score هو الـ metric الصح، وبيتحسب إزاي؟

> [!note]- الإجابة
> لما الـ precision والـ recall مهمين زي بعض ومش تقدر تحسّن واحد على حساب التاني — زي علاج مرضى اتصنفوا غلط إنهم عيّانين. الـ F1 هو المتوسط التوافقي بتاعهم: 2 * precision * recall / (precision + recall).

## 5. موديل الـ regression بتاعك MAE = 16.1 وRMSE = 19.7. كل رقم معناه إيه، وليه الـ RMSE أكبر؟

> [!note]- الإجابة
> الـ MAE هو متوسط الخطأ المطلق؛ والـ RMSE هو الجذر التربيعي لمتوسط مربع الخطأ وبنفس وحدات الـ target. الـ RMSE أكبر لأن التربيع بيعاقب الأخطاء الكبيرة جامد، فكام غلطة كبيرة بيشدوا الـ RMSE لفوق أكتر من الـ MAE.

## 6. قيم R2 اللي هي 1 و0 و-0.2 كل واحدة بتقولك إيه عن موديل regression؟

> [!note]- الإجابة
> R2 = 1: تنبؤات مثالية، الـ explained variance بيساوي الـ total variance. R2 = 0: الموديل مش بيشرح أي variance، مش أحسن من التنبؤ دايماً بالمتوسط. R2 = -0.2: أسوأ من التنبؤ بالمتوسط — الـ unexplained variance أكبر من الـ total variance.

## 7. موديل خطي بيظبط target من نوع log-normal بشكل وحش. الفيديو عمل إيه عشان يصلحه، وإيه اللي حصل للـ metrics؟

> [!note]- الإجابة
> حوّل الـ target — نسخ Box-Cox وlog — فالداتا اتركزت أكتر حوالين خط التظبيط. الـ R2 زاد بشكل ملحوظ والـ MAE والـ MSE والـ RMSE كلهم اتحسنوا جداً، بما يطابق التحسن البصري.

## 8. الـ k-means على blobs بيدي silhouette 0.84 وDavies-Bouldin 0.22 في حالة، وsilhouette 0.58 مع Davies-Bouldin 0.6 في حالة تانية. أنهي clustering أحسن والـ metrics معناها إيه؟

> [!note]- الإجابة
> الأول: الـ silhouette (cohesion قدام separation، من -1 لـ 1) أعلى والـ Davies-Bouldin (التماسك قدام البعد عن أقرب cluster، الأقل أحسن) أقل، فالـ clusters كثيفة ومنفصلة كويس. في التاني، الـ clusters منتشرة أكتر، وكام silhouette coefficient سالب بيلمّح لتصنيفات غلط محتملة.

## 9. اذكر التلاتة external clustering metrics من الفيديو ومدى أو معنى كل واحد.

> [!note]- الإجابة
> الـ adjusted Rand index: من -1 لـ 1، حيث 1 تطابق مثالي مع الـ true labels، و0 عشوائي، والسالب أسوأ من العشوائي. الـ normalized mutual information: من 0 لـ 1، المعلومات المشتركة بين الـ clusters والـ labels. الـ Fowlkes-Mallows index: المتوسط الهندسي للـ precision والـ recall على الأزواج، الأعلى أحسن. التلاتة محتاجين ground truth labels.

## 10. إزاي تقيّم اختصار PCA، ومثال الـ iris ورّى إيه؟

> [!note]- الإجابة
> بالـ explained variance ratio لكل component ومنحنى الـ cumulative (محتاج كام component)، والـ reconstruction error (الأقل أحسن)، والـ neighborhood preservation لطرق الـ manifold. على iris، الـ PC1 تقريباً بيفصل الأنواع التلاتة وأول اتنين components فيهم معظم الـ variance، فبعدين كفاية لتصوّر الـ classes.

## 11. إيه هو الـ data snooping، والتقسيم الثلاثي بيمنعه إزاي؟

> [!note]- الإجابة
> الـ data snooping هو إنك تشيك على الأداء على الـ test data وانت لسه بتحسّن الـ hyperparameters — فعلياً بتظبط الموديل على الـ test set وبيعمل overfit. التقسيم الثلاثي بيفصل التظبيط عن التقييم النهائي: ظبط على داتا التدريب والـ validation، والمس الـ test set المحجوز مرة واحدة في الآخر.

## 12. اوصف الـ K-fold cross-validation وفايدتين فوق الـ validation set الواحدة. وإمتى تستخدم النسخة الـ stratified؟

> [!note]- الإجابة
> قسّم الداتا لـ K folds متساوية (عادة 5 لـ 10)؛ لكل fold، درّب على الـ K-1 folds الباقيين، تحقق على الـ fold المحجوزة، واجمع الـ scores عشان تختار الـ hyperparameters. الفوايد: كل نقطة بتستخدم في التدريب والـ validation (استغلال داتا أحسن)، وتغيير الـ validation fold بيقلل الـ overfitting على جزء واحد، وبيدي تقدير تعميم أقوى. استخدم stratified CV للـ classification غير المتوازن عشان كل fold يحافظ على توزيع الـ classes.

## 13. الـ ridge قدام الـ lasso: العقوبة، التأثير على الـ coefficients، وأنهي كسب محاكاة الفيديو؟

> [!note]- الإجابة
> الـ ridge بيستخدم عقوبة L2 (لامدا في مجموع مربعات الـ coefficients) وبيصغّر الـ coefficients ناحية الصفر. الـ lasso بيستخدم عقوبة L1 (لامدا في مجموع القيم المطلقة) ويقدر يصغّر الـ coefficients لصفر بالظبط، شغال كأداة اختيار features. الـ lasso أداؤه الأحسن في كل سيناريوهات الفيديو، خصوصاً مع coefficients sparse وSNR واطي؛ في مقارنة الاختبار الـ MSE بتاعه كان أصغر بحوالي 30 مرة من الـ ridge والـ linear العادي.

## 14. موديل أسعار بيوت بيستخدم feature يساوي متوسط سعر كل البيوت في الـ dataset وبيجيب score رائع على الـ test set. إيه اللي غلط، وإزاي تبني الـ pipeline عشان تتجنب النوع ده من المشاكل؟

> [!note]- الإجابة
> Data leakage: الـ feature فيه معلومات من الـ dataset كلها، بما فيها بيوت الاختبار والمستقبل، ومش هيكون متاح في الـ production — والـ test set الملوث مش يقدر يكتشفه. تجنّب الإحصائيات العامة من الـ dataset كلها، خلي train وvalidation وtest منفصلين، وحط الـ preprocessing جوه Pipeline بيتمرر للـ GridSearchCV فبيتظبط لوحده على كل training fold وبيتطبق بس على الـ validation fold. مع الداتا الزمنية، استخدم time-series split عشان التدريب دايماً يسبق الاختبار.
