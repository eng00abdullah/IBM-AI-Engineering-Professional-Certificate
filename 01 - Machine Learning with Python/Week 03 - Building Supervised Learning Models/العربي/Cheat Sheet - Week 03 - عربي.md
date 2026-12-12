# ملخص قوانين الأسبوع 3: Building Supervised Learning Models

## الـ Classification

- Supervised task: التنبؤ بـ class label (category) مش رقم.
- الـ training: نتعلم mapping من الـ features للـ labels؛ ونلاقي الـ decision boundary اللي بيفصل بين الـ classes.
- أمثلة: صورة كلب ولا قطة، diabetes أيوه ولا لأ، spam ولا مش spam.

## الـ KNN

- Lazy و non-parametric: بيحفظ الـ training data، وبيتنبأ وقت الاستعلام.
- الـ classification: الـ majority vote بتاع أقرب K جيران.
- الـ regression: متوسط قيم الـ target بتاع أقرب K جيران.
- الـ K الصغير: variance عالية، حساس للـ noise، وممكن يعمل overfit. الـ K الكبير: boundary أنعم، bias أعلى، وممكن يعمل underfit.
- قاعدة شائعة: $K \approx \sqrt{n}$، أو نختار الـ K بالـ cross-validation.
- الـ distance metrics: الـ Euclidean (خط مستقيم)، والـ Manhattan (خطوط الشبكة)، والـ Minkowski (بتعمّم الاتنين).
- الـ feature scaling مهم: الـ features اللي الـ range بتاعها كبير بتسيطر على المسافة من غير scaling.
- الـ weights: `"uniform"` (متساوي) أو `"distance"` (الأقرب بيتحسب أكتر).

## الـ Decision trees

- الـ internal node: test على feature. الـ branch: نتيجة الـ test. الـ leaf: التنبؤ.
- بتشتغل classification و regression، وداتا numerical و categorical.
- معايير الـ split (للـ classification): الـ information gain والـ Gini impurity والـ entropy.

$$
Entropy = -\sum_{i} p_i \log_2 p_i, \qquad Gini = 1 - \sum_{i} p_i^2
$$

- الهدف: leaves نقية، وأعلى information gain / أقل impurity.
- الـ pruning بيوقف الـ overfitting: الـ pre-pruning (max_depth, min_samples_leaf) أو الـ post-pruning (نكبّر كاملة وبعدين نقص).
- الـ Hyperparameters: max_depth و min_samples_split و min_samples_leaf.
- مثال التنس: Outlook -> مشمس: الـ Humidity (عالية: No، عادية: Yes)؛ غائم: Yes؛ ممطر: الـ Wind (ضعيفة: Yes، قوية: No).
- مثال الأدوية: أول split على نسبة الـ Na/K أقل من أو يساوي 15.28؛ والـ leaves بتتوقع Drug Y / A / B / C / X.

## الـ Regression trees

- نفس الشكل، بس الـ leaves بتتوقع رقم: متوسط قيم الـ target اللي في الـ leaf.
- مثال: leaf فيها $200k و $220k و $210k و $230k و $240k بتتوقع $220k.
- معيار الـ split: الـ variance reduction / الـ MSE.

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

- التنبؤات piecewise constant: نفس القيمة لكل الـ instances اللي في الـ leaf.
- الـ pruning: max_depth و min_samples_leaf و cost-complexity pruning.

## الـ SVM

- بيلاقي الـ hyperplane اللي بيعظّم الـ margin بين الـ classes.
- الـ support vectors: النقط الأقرب للـ hyperplane؛ هم بس اللي بيحددوه.
- الـ kernel trick: بنحوّل الداتا لمساحة أبعادها أعلى وهناك بتبقى linearly separable، وبعدين بنرجّع. الـ kernels: linear و polynomial و RBF.
- الـ C: التوازن بين حجم الـ margin وأخطاء التصنيف. الـ C الصغير: margin أوسع وأخطاء أكتر. الـ C الكبير: أشد، وممكن يعمل overfit.
- الـ gamma (RBF): تأثير كل مثال بيوصل لحد فين. الـ gamma الصغير: boundary أنعم. الـ gamma الكبير: boundary أعقد.
- الـ soft margin: الـ slack variables بتسمح ببعض التصنيفات الغلط مقابل margin أحسن.
- كويس للداتا اللي فيها features كتير والـ samples القليلة؛ بطيء على الداتا الكبيرة؛ ومحتاج تظبيط.

## الـ Bias والـ variance

- الـ bias: التنبؤات على الهدف ولا لأ (systematic error، الـ accuracy). الـ bias القليل = التنبؤات متمركزة على الحقيقة.
- الـ variance: التنبؤات منتشرة قد إيه عبر الـ training sets المختلفة (الـ precision). الـ variance القليل = التنبؤات متجمعة بإحكام.
- الـ OLS fit الـ bias بتاعه 0.22؛ ونفس الموديل متزاح لتحت 4 وحدات: الـ bias 4.22.
- لما الـ complexity يزيد: الـ bias بينزل والـ variance بيعلى. والنقطة المثالية في النص.
- الـ complexity القليل: bias عالي، underfitting. الـ complexity العالي: variance عالي، overfitting.
- الـ irreducible error (الـ random noise) مش ممكن يتشال أبداً.

## الـ Ensembles

- الـ weak learner: أحسن من التخمين العشوائي بشوية، bias عالي و variance قليل، وبيعمل underfit.
- الـ strong learner: bias قليل و variance عالي، وبيميل للـ overfit.
- الـ bagging (bootstrap aggregating): ندرّب نفس الـ algorithm على bootstrapped subsets وناخد متوسط التنبؤات. بيقلل الـ variance وبيحارب الـ overfitting. الـ base learners: variance عالي و bias قليل، متدربين بالتوازي.
- الـ random forests: bagging بشجر قرارات. شجر سطحية، والمتوسط بيقلل الـ variance.
- الـ boosting: weak learners ورا بعض، كل واحد بيصحح أخطاء اللي قبله. الأمثلة اللي اتصنفت غلط وزنها بيزيد. بيقلل الـ bias وبيحارب الـ underfitting. الـ base learners: variance قليل و bias عالي.
- أشهر الـ boosting: الـ Gradient Boosting والـ XGBoost والـ AdaBoost.

## مرجع سريع لـ sklearn

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

DecisionTreeClassifier(criterion="entropy", max_depth=4)
DecisionTreeRegressor(max_depth=4)
SVC(kernel="rbf", C=1.0)
KNeighborsClassifier(n_neighbors=5, weights="uniform")
RandomForestClassifier(n_estimators=100)
GradientBoostingClassifier()
```

## لينكات

- [[01 - Classification - عربي]]
- [[02 - Decision Trees - عربي]]
- [[03 - Regression Trees - عربي]]
- [[04 - Supervised Learning with SVMs - عربي]]
- [[05 - Supervised Learning with KNN - عربي]]
- [[06 - Bias, Variance, and Ensemble Models - عربي]]
