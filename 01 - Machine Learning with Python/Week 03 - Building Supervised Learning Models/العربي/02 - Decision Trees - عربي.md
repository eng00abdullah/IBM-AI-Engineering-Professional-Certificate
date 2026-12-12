# الـ Decision Trees

الكورس: Machine Learning with Python — الأسبوع 3: Building Supervised Learning Models
الفيديو 2 من 6 (7 دقايق) — النسخة الإنجليزي: [[02 - Decision Trees]]

## الفكرة باختصار

الـ decision tree هو supervised algorithm بيشتغل classification و regression. هو موديل شبه الشجرة: كل internal node هو test على feature، وكل branch هو نتيجة الـ test، وكل leaf هو التنبؤ. الـ trees مشهورة لأنها بديهية وسهلة في الفهم، وبتتعامل مع الداتا الـ numerical والـ categorical. الشجرة بتتبني عن طريق الـ recursive splitting: بنقسّم الداتا لـ subsets، وبنحاول نخلي كل subset متجانسة قد ما نقدر في الـ target variable.

## مثال: هنلعب تنس ولا لأ؟

عايزين نتوقع إذا كان حد هيلعب تنس من حالة الطقس. الشجرة بتبدأ من الـ root node اللي بيختبر الـ outlook:

- لو الـ outlook مشمس (sunny)، نختبر الـ humidity: لو عالية يبقى "No"، ولو عادية يبقى "Yes".
- لو الـ outlook غائم (overcast)، التنبؤ "Yes" على طول.
- لو الـ outlook ممطر (rainy)، نختبر الـ wind: لو ضعيفة يبقى "Yes"، ولو قوية يبقى "No".

لو مشيت من الـ root لحد الـ leaf، هتعرف بالظبط ليه الموديل تنبأ باللي تنبأ بيه.

الشجرة الكاملة من الفيديو:

![](../Charts/chart-tennis-tree.png)

## الشجرة بتتبني إزاي: الـ recursive partitioning

في كل node، الـ algorithm بيختار أحسن feature يقسّم عليها، باستخدام criterion زي الـ information gain أو الـ Gini impurity أو الـ entropy.

- الـ information gain بيقيس قد إيه الـ feature بتقلل الـ uncertainty عن الـ target.
- الـ Gini impurity بيقيس احتمال إننا نصنّف عنصر عشوائي غلط لو صنّفناه حسب توزيع الـ labels في الـ node.
- الـ entropy بيقيس كمية الـ uncertainty أو الفوضى في الداتا.

الهدف إننا نختار splits تعظّم الـ information gain أو تقلل الـ impurity، عشان الـ leaves تبقى pure — كل الأمثلة في الـ leaf من نفس الـ class.

$$
Entropy = -\sum_{i} p_i \log_2 p_i, \qquad Gini = 1 - \sum_{i} p_i^2
$$

## مثال أكبر: أنهي دوا؟

خد dataset أدوية فيه سن المريض والجنس والضغط والكوليسترول ونسبة الصوديوم للبوتاسيوم (Na/K)، وعايزين نتوقع أنهي دوا المريض ياخده. الشجرة بتبدأ باختبار نسبة الـ Na/K: لو أقل من أو يساوي 15.28 نمشي في اتجاه، ولو أكبر نمشي في الاتجاه التاني. وبعدين بتكمّل تقسيم على السن والكوليسترول والضغط لحد ما توصل لـ leaf بتتوقع دوا معين: Drug Y أو Drug A أو Drug B أو Drug C أو Drug X. شجرة واحدة تقدر تتعامل مع features كتير و classes كتير في نفس الوقت.

## الـ Pruning: منع الـ overfitting

الشجرة اللي بتكبر أوي بتحفظ الـ training data، بما فيها الـ noise، وبيبقى أداؤها وحش على الداتا الجديدة. ده هو الـ overfitting. الـ pruning بيشيل الـ branches اللي ملهاش قيمة:

- الـ pre-pruning بيمنع الشجرة من الأول إنها تكبر أوي، عن طريق حدود زي الـ maximum depth أو الـ minimum samples per leaf.
- الـ post-pruning بيكبّر الشجرة كاملة الأول، وبعدين بيشيل الـ branches اللي مش بتحسّن الأداء على الـ validation data.

## الـ Hyperparameters

الإعدادات اللي بتتحكم في بناء الشجرة:

- الـ maximum depth بتاع الشجرة.
- أقل عدد samples لازم عشان نقسّم node.
- أقل عدد samples لازم عشان يكونوا في leaf node.

شجرة عميقة أوي بتعمل overfit، وشجرة سطحية أوي بتعمل underfit. تظبيط القيم دي هو اللي بيفرق بين شجرة بتحفظ وشجرة بتعمّم.

## المميزات والعيوب

المميزات: سهلة في الفهم والتفسير، محتاجة data preprocessing قليل، بتتعامل مع الداتا الـ numerical والـ categorical، وبتلقط العلاقات الـ non-linear.

العيوب: سهل تعمل overfit مع الـ deep trees، حساسة للتغييرات الصغيرة في الداتا، وغالباً أضعف من الـ random forests أو الـ gradient boosting في الـ datasets المعقدة. ومع كده، الـ trees هي algorithm أساسي — وحجر الأساس بتاع الـ ensemble methods في فيديو 6.

## الكود (sklearn)

```python
from sklearn.tree import DecisionTreeClassifier

clf = DecisionTreeClassifier(criterion="entropy", max_depth=4)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

الفيديو بيستخدم الـ drug dataset، والـ target هو الدوا اللي اتوصف.

> [!tip]- تلميح
> لو الشجرة عملت overfit، متقبلش كده على طول — جرّب الأول تقلل الـ max_depth أو تزوّد الـ min_samples_leaf قبل ما تنط لموديل أعقد.

## جرّب بنفسك

1. في شجرة التنس، إيه التنبؤ لما الـ outlook يكون مشمس والـ humidity عالية؟
2. ليه leaf فيها classes مختلطة (مثلاً 4 Yes و 1 No) الـ impurity بتاعتها أعلى من leaf نقية؟

## لينكات

- اللي قبله: [[01 - Classification - عربي]]
- اللي بعده: [[03 - Regression Trees - عربي]]
