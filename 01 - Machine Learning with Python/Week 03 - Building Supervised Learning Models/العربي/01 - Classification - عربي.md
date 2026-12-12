# الـ Classification

الكورس: Machine Learning with Python — الأسبوع 3: Building Supervised Learning Models
الفيديو 1 من 6 (5 دقايق) — النسخة الإنجليزي: [[01 - Classification]]

## الفكرة باختصار

الـ classification هو supervised learning task الموديل فيه بيحط الملاحظات الجديدة في categories جاهزة. الـ output بيبقى category (class label) مش رقم. زي ما نفرّق صورة بين "كلب" و"قطة" على حسب features زي اللون والحجم والشكل.

الموديل بيتعلم من dataset فيه labeled examples: كل مثال ليه input features و label. الـ training معناه إننا نلاقي أحسن decision boundary يفصل بين الـ classes، عشان لما تيجي داتا جديدة الموديل يعرف يتوقع الـ label من الـ features.

الرسمة اللي تحت فيها class اتنين والحد الفاصل بينهم. أي نقطة جديدة بتقع على ناحية من الخط، والناحية دي هي اللي بتحدد الـ class بتاعها.

![](../Charts/chart-class-boundary.png)

## الـ K-nearest neighbors (KNN)

الـ KNN من أبسط classification algorithms. لما نقطة جديدة تيجي، بيبص على أقرب K نقطة في الـ training data وبياخد الـ majority class بتاعتهم.

- لو K = 1، النقطة الجديدة بتاخد class أقرب جار ليها.
- لو K = 5، بتاخد الـ majority class بتاع أقرب 5 جيران.
- أحسن K بنختارها بالـ cross-validation: نقسّم الداتا لـ subsets، ندرّب على شوية ونختبر على الباقي، ونكرر ده لقيم K مختلفة، ونحتفظ بالـ K اللي أداؤه أحسن.

### مثال: الـ diabetes

عايزين نصنّف مريض عنده diabetes ولا لأ، باستخدام features زي الـ BMI والسن. في الداتا، الدواير مرضى معندهمش diabetes، والـ crosses مرضى عندهم diabetes. مريض جديد الـ BMI بتاعه 30 وعنده 50 سنة. مع K = 3، الموديل بيلاقي أقرب 3 مرضى؛ لو 2 منهم عندهم diabetes، المريض الجديد بيتصنف إنه عنده diabetes.

## الـ Decision trees

الـ decision tree بيبني شجرة قرارات. كل internal node بيعمل test على feature، وكل branch هو نتيجة الـ test ده، وكل leaf هي class label. في الـ diabetes، الـ root node ممكن يختبر إذا كان الـ BMI أقل من 30 ولا لأ؛ والـ nodes اللي بعدها بتختبر السن أو الـ glucose level عشان تضيّق التصنيف. الـ trees سهلة في الفهم والرسم، وبتوريك أنهي features مهمة في التصنيف.

## الـ Support vector machines (SVM)

الـ SVM بيرسم hyperplane يفصل بين الـ classes، وبيختار الـ hyperplane اللي بيعظّم الـ margin — المسافة بين الـ hyperplane وأقرب نقط من كل class، والنقط دي اسمها support vectors. الـ SVMs قوية في الداتا اللي فيها features كتير والحدود المعقدة. في صور القطط والكلاب، الـ SVM ممكن يستخدم الـ color histograms أو الـ edge features عشان يفصل بين الـ class اتنين.

## الـ Logistic regression

برغم الاسم، الـ logistic regression هو classification algorithm مش regression algorithm. بيقدّر احتمال إن الـ instance ينتمي لـ class معينة، باستخدام الـ sigmoid function اللي بتحوّل أي رقم لقيمة بين 0 و 1. التنبؤ بيستخدم threshold، غالباً 0.5: فوقه يبقى class 1، وتحته يبقى class 0. في الـ diabetes، احتمال 0.7 فوق 0.5، فالمريض بيتصنف إنه عنده diabetes.

الـ logistic regression مفيد كمان لما تحب تفهم علاقة الـ features باحتمال الـ class. الـ coefficients بتوري قوة واتجاه تأثير كل feature، وده بيساعد في تحديد عوامل الخطر زي الـ BMI والسن والـ glucose level. بيشتغل كويس لما الداتا تكون linearly separable، لكن ممكن يتعب مع الحدود الـ non-linear المعقدة.

> [!tip]- تلميح
> الـ logistic regression تصنيف مش regression — الاسم جاي من الـ logistic (sigmoid) function اللي بيستخدمها، مش من اللي بيتنبأ بيه.

## جرّب بنفسك

1. مريض جديد BMI بتاعه 30 وعنده 50 سنة. مع K = 3، أقرب 3 مرضى هم: diabetes، مفيش diabetes، diabetes. التنبؤ هيبقى إيه؟
2. ليه بنستخدم threshold 0.5 في الـ logistic regression، وإيه اللي يحصل لو الاحتمال المتوقع طلع 0.5 بالظبط؟

## لينكات

- اللي بعده: [[02 - Decision Trees - عربي]]
