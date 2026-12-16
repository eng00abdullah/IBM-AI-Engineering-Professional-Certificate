# الـ Bias, Variance, and Ensemble Models

الكورس: Machine Learning with Python — الأسبوع 3: Building Supervised Learning Models
الفيديو 6 من 6 (6 دقايق) — النسخة الإنجليزي: [[06 - Bias, Variance, and Ensemble Models]]

## الفكرة باختصار

الـ bias والـ variance هما الطريقتين اللي الموديل ممكن يغلط بيهم، وبيشدّوا في اتجاهين عكس بعض. فهمهم بيشرح الـ underfitting والـ overfitting، وليه الـ ensemble methods بتشتغل.

## لوحات السهام: الـ bias والـ variance كـ accuracy وprecision

الفيديو بيستخدم أربع لوحات سهام. تخيّل إن كل سهم هو تنبؤ من موديل اتدرّب على عينة داتا مختلفة.

- الـ bias هو السهام على الهدف ولا لأ: الـ bias القليل معناه إن السهام بتيجي قريب من المركز، والـ bias العالي معناه إنها بتيجي بعيدة عن المركز في اتجاه واحد بشكل منهجي. وفي الموديلات، الـ bias هو الخطأ المنهجي اللي بييجي من افتراضات تبسيطية غلط — زي افتراض خط مستقيم والنمط الحقيقي منحني.
- الـ variance هو السهام منتشرة قد إيه: الـ variance القليل معناه إن السهام متجمعة قريب من بعض، والـ variance العالي معناه إنها متناثرة. وفي الموديلات، الـ variance هو الموديل بيتغير قد إيه لما يتدرب على عينة داتا مختلفة.

الأربع لوحات بيغطوا كل الاحتمالات: الـ bias القليل مع الـ variance القليل هو الهدف (تجميعة محكمة على المركز)، والـ bias القليل مع الـ variance العالي دقيق في المتوسط بس مش ثابت، والـ bias العالي مع الـ variance القليل غلط بشكل ثابت في نفس الاتجاه، والـ bias العالي مع الـ variance العالي غلط ومش ثابت.

![](../Charts/chart-dartboard.png)

> [!tip]- تلميح
> لوحة السهام مجرد تشبيه للفهم: الـ bias = خطأ منهجي من افتراضات تبسيطية غلط، والـ variance = الموديل بيتغير قد إيه مع داتا تدريب مختلفة. موديل ممكن يبقى دقيق (precise) بس متحيز (biased) — بيضرب نفس المكان الغلط كل مرة.

## الـ prediction bias، بالأرقام

الـ prediction bias هو متوسط الفرق بين اللي الموديل بيتوقعه وقيم الـ target الحقيقية. الموديل المثالي الـ bias بتاعه صفر. الفيديو بيعرض رسمة فيها نقط زرقا وخط الـ linear ordinary least squares (OLS): الخط الأزرق الـ bias بتاعه 0.22. والخط الأحمر هو نفس الموديل بس متزاح لتحت 4 وحدات، والـ bias بتاعه بيقفز لـ 4.22. نفس الشكل ونفس الـ variance — بس الموديل المتزاح بعيد بشكل منهجي، فالـ bias بتاعه أعلى بكتير.

الرسمة اللي تحت بتوضح الخطين: خط الـ OLS الأزرق قاعد على الداتا، والخط الأحمر المتزاح قاعد تحتها.

![](../Charts/chart-ols-bias.png)

## الـ prediction variance

الـ prediction variance بيقيس تنبؤات الموديل بتتغير قد إيه لما يتدرب على subsets مختلفة من نفس الـ dataset. الموديل اللي الـ variance بتاعه عالي حساس أوي لاختيار الـ training data اللي وقع عليها، فبيعمل overfit: بيتتبع الـ noise والـ outliers في الـ training data بدل النمط الحقيقي.

الفيديو بيعرض نقط برتقالية ماشية على نمط non-linear، مع كذا موديل كل واحد متدرّب على training set عشوائي. لو الـ variance قريب من الصفر، المنحنيات كانت هتتطابق تقريباً. بس هي مختلفة، خصوصاً في الأول والآخر — التمايل ده هو الـ prediction variance، علامة إن التنبؤات مش ثابتة.

## الـ tradeoff

الرسمة دي بتوضح إزاي الـ bias والـ variance بيتحركوا لما الموديل يبقى أعقد ويطابق الـ training data أكتر: لما الـ complexity يزيد، الـ bias (المنحنى الأزرق) بينزل والـ variance (المنحنى الأخضر) بيعلى.

![](../Charts/chart-bias-variance.png)

- الـ complexity القليل: الـ bias عالي، فالتنبؤات وحشة حتى على الـ training data. ده الـ underfitting.
- الـ complexity العالي: الـ variance عالي، فالموديل حساس أوي للـ training data وبيأدي وحش على الداتا اللي مشافهاش. ده الـ overfitting.
- الخط المتقطع العمودي بيشاور على النقطة المثالية، اللي فيها الـ complexity مظبوط والـ total error أقل حاجة. وفي error مش ممكن يتشال أبداً، زي الـ random noise في الداتا.

## الـ weak learners والـ strong learners

الـ weak learner هو موديل أداؤه أحسن من التخمين العشوائي بشوية بس: bias عالي و variance قليل، فبيعمل underfit. أما الـ strong learner فعنده bias قليل و variance عالي، فبيميل للـ overfit. والـ bagging والـ boosting هما ensemble methods بتوازن بين الاتنين. والـ decision والـ regression trees هم الـ base learners المعتادين، لأن الـ bias والـ variance بتاعتهم سهل يتظبطوا بتغيير العمق.

## الـ bagging: المتوسط بيقلل الـ variance

الـ bagging (bootstrap aggregating) بيدرّب نفس الـ algorithm مرات كتير على bootstrapped subsets من الداتا — عينات عشوائية بتتسحب مع الإرجاع — وبعدين بياخد متوسط التنبؤات. الفيديو بيعرض عيلة منحنيات من fits متكررة: تقدر تشوف الـ variance في الطرفين. والمتوسط بتاعهم، اللي ظاهر كمنحنى متقطع، بيقلل الـ prediction variance جامد وبيقلل خطر الـ overfitting.

الرسمة اللي تحت بتوضح كذا fit متمايل على نفس الداتا والمتوسط الأملس بتاعهم.

![](../Charts/chart-bagging.png)

والـ random forests هي طريقة bagging: شجر قرارات كتير متدربة على bootstrapped datasets. الشجر مش لازم تبقى عميقة. الشجر السطحية الـ prediction variance بتاعتها عالية، والـ averaging بيقلل الـ variance ده جامد وبيزوّد الـ bias شوية بس — فالتركيز بيبقى على إن الـ bias يفضل قليل.

## الـ boosting: تصحيح الأخطاء بيقلل الـ bias

الـ boosting بيبني سلسلة من الـ weak learners، كل واحد بيصحح أخطاء اللي قبله. بعد كل جولة، الـ weights بتاعة الأمثلة اللي اتصنفت غلط بتزيد، والـ weights بتاعة الأمثلة اللي اتصنفت صح بتقل، فالـ learner اللي بعدها بيركّز على الغلطات. والموديل النهائي هو weighted sum بتاع الـ weak learners. وبتقليل الـ prediction error بشكل منهجي، الـ boosting بيقلل الـ bias. ومن أشهر الـ boosting algorithms: الـ Gradient Boosting والـ XGBoost والـ AdaBoost.

## الـ bagging مقابل الـ boosting

الـ boosting بيزوّد الـ model complexity وبيقلل الـ bias؛ والـ bagging بيقلل الـ variance. باختصار:

- الـ bagging بيحارب الـ overfitting: بيجمع base learners عندهم variance عالي و bias قليل، متدربين بالتوازي على عينات bootstrapped، والمتوسط بتاعهم بيقلل الـ variance.
- الـ boosting بيحارب الـ underfitting: بيدرّب base learners عندهم variance قليل و bias عالي واحد ورا التاني، كل واحد بيبني على نتيجة اللي قبله، وبيقلل الـ bias تدريجياً.

## جرّب بنفسك

1. تنبؤات موديل متجمعة بإحكام بس أقل من القيمة الحقيقية بـ 5 وحدات في كل نقطة اختبار. ده bias عالي ولا variance عالي؟
2. ليه المتوسط بتاع شجر كتير في الـ random forest بيقلل الـ variance بس مش بيقلل الـ bias أوي؟

## لينكات

- اللي قبله: [[05 - Supervised Learning with KNN - عربي]]
