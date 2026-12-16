# أسئلة تدريب - الأسبوع 3

جاوب على كل سؤال الأول، وبعدين افتح الإجابة المطوية عشان تراجع نفسك.

## 1. الـ classification بيتنبأ برقم ولا بـ category؟

> [!note]- الإجابة
> بـ category (class label). التنبؤ برقم ده الـ regression.

## 2. مع K = 3، أقرب الجيران لنقطة جديدة هم: diabetes، مفيش diabetes، diabetes. التنبؤ بتاع الـ KNN هيبقى إيه؟

> [!note]- الإجابة
> Diabetes، بالـ majority vote: 2 من 3 جيران عندهم diabetes.

## 3. في الـ decision tree، الـ internal node بيختبر إيه، والـ leaf فيها إيه؟

> [!note]- الإجابة
> الـ internal node بيختبر feature، وكل branch هو نتيجة الـ test ده. والـ leaf فيها التنبؤ: class label في الـ classification، أو رقم في الـ regression.

## 4. في شجرة التنس، إيه التنبؤ لما الـ outlook يبقى ممطر والـ wind قوية؟

> [!note]- الإجابة
> No. الـ outlook الممطر بيودي لاختبار الـ wind، والـ wind القوية بتتوقع "No".

## 5. إيه أول split في شجرة الـ drug dataset، وإيه الأدوية الخمسة اللي بتتوقعها؟

> [!note]- الإجابة
> أول split بيختبر إذا كانت نسبة الصوديوم للبوتاسيوم (Na/K) أقل من أو تساوي 15.28. والـ leaves بتتوقع Drug Y أو Drug A أو Drug B أو Drug C أو Drug X.

## 6. إيه الفرق بين الـ pre-pruning والـ post-pruning؟

> [!note]- الإجابة
> الـ pre-pruning بيمنع الشجرة من الأول إنها تكبر أوي (بحدود زي max_depth أو min_samples_leaf). والـ post-pruning بيكبّر الشجرة كاملة الأول، وبعدين بيشيل الـ branches اللي مش بتحسّن الأداء على الـ validation data.

## 7. في leaf بتاعة regression tree فيها بيوت أسعارهم $200,000 و $220,000 و $210,000 و $230,000 و $240,000. الشجرة هتتوقع إيه لبيت جديد في الـ leaf دي، وليه؟

> [!note]- الإجابة
> $220,000، متوسط الأسعار الخمسة. الـ leaf بتاعة الـ regression tree بتتوقع متوسط قيم الـ target اللي فيها.

## 8. ليه الـ regression tree بيستخدم الـ MSE كـ split criterion بدل الـ Gini impurity؟

> [!note]- الإجابة
> الـ Gini impurity بيقيس اختلاط الـ class labels، وده ليه معنى بس مع الـ categories. والـ regression بيتنبأ بأرقام، فبيقسّم على الـ variance reduction اللي بيتقاس بالـ MSE.

## 9. إيه هم الـ support vectors، وإيه اللي بيحصل لو حرّكت واحد منهم؟

> [!note]- الإجابة
> الـ support vectors هم أقرب نقط للـ hyperplane. هم اللي بيحددوا مكانه، فتحريك واحد منهم بيحرّك الـ hyperplane. وتحريك نقطة مش support vector مش بيعمل حاجة، طالما مبقتش support vector والحل الأمثل فضل هو هو.

## 10. الداتا على شكل دواير متحدة المركز، class جوه و class برّه. ليه الخط المستقيم مش قادر يفصل بينهم، وإيه اللي بيحل المشكلة؟

> [!note]- الإجابة
> مفيش خط مستقيم يقدر يقطع الدايرة اللي جوه بعيد عن الحلقة اللي برّه. والـ kernel trick بيحوّل الداتا لمساحة أبعادها أعلى وهناك بتبقى linearly separable، وبعدين بيرجّع الـ boundary — مثلاً بالـ RBF kernel.

## 11. الـ C والـ gamma في الـ SVM بيتحكموا في إيه؟

> [!note]- الإجابة
> الـ C بيتحكم في التوازن بين حجم الـ margin وأخطاء التصنيف: الـ C الصغير بيسمح بـ margin أوسع مع أخطاء أكتر، والـ C الكبير أشد وممكن يعمل overfit. والـ gamma (مع الـ RBF kernel) بيتحكم في تأثير كل مثال بيوصل لحد فين: الـ gamma الصغير بيدي حدود أنعم، والـ gamma الكبير بيدي حدود أعقد.

## 12. الـ K الصغير بيخلي الـ KNN حساس للـ noise. الـ K الكبير بيعمل إيه، وبنختار الـ K إزاي في الواقع؟

> [!note]- الإجابة
> الـ K الكبير بينعّم الـ decision boundary، وبيقلل الـ variance بس بيزوّد الـ bias، وممكن يعمل underfit. وبنختار الـ K بالـ cross-validation، أو بقاعدة الـ K يساوي الجذر التربيعي لعدد الـ training samples.

## 13. الـ bias هو خطأ منهجي من افتراضات تبسيطية غلط، والـ variance هو الموديل بيتغير قد إيه مع داتا تدريب مختلفة. تنبؤات موديل متجمعة بإحكام بس دايماً أقل من القيمة الحقيقية بـ 5 وحدات. ده bias عالي ولا variance عالي؟

> [!note]- الإجابة
> Bias عالي. التنبؤات ثابتة (variance قليل) بس بعيدة عن الهدف بشكل منهجي.

## 14. الـ bagging والـ boosting بيختلفوا إزاي في اللي بيصلّحوه وفي طريقة تدريب الـ base learners؟

> [!note]- الإجابة
> الـ bagging بيحارب الـ overfitting عن طريق إنه يدرّب base learners عندهم variance عالي و bias قليل بالتوازي على عينات bootstrapped وياخد متوسطهم، وده بيقلل الـ variance. والـ boosting بيحارب الـ underfitting عن طريق إنه يدرّب weak learners عندهم variance قليل و bias عالي واحد ورا التاني، كل واحد بيصحح أخطاء اللي قبله، وده بيقلل الـ bias.
