# الـ Regression Trees

الكورس: Machine Learning with Python — الأسبوع 3: Building Supervised Learning Models
الفيديو 3 من 6 (6 دقايق) — النسخة الإنجليزي: [[03 - Regression Trees]]

## الفكرة باختصار

الـ regression tree هو decision tree بيتنبأ برقم مستمر بدل class label. الشكل هو هو — الـ internal nodes بتختبر features، والـ branches هي النتايج، والـ leaves هي التنبؤات — بس الـ leaf هنا بتتنبأ بقيمة رقمية، غالباً متوسط قيم الـ target اللي في الـ leaf دي.

## مثال: أسعار البيوت

عشان نتوقع سعر بيت من عدد أوض النوم والمساحة والمكان، الـ regression tree ممكن يبدأ يقسّم على المساحة: أقل من 2000 قدم مربع يروح في اتجاه، وأكبر يروح في الاتجاه التاني. وبعدين تقسيمات تانية على عدد الأوض أو المكان. وفي كل leaf، السعر المتوقع هو متوسط أسعار البيوت اللي في الـ leaf. بالطريقة دي الشجرة بتلقط العلاقات الـ non-linear بين الـ features والسعر.

## بيختار الـ split إزاي؟

الـ classification trees بتقسّم على الـ information gain أو الـ Gini impurity. أما الـ regression trees فبتقسّم على الـ variance reduction، أو بالمعنى المكافئ الـ mean squared error (MSE):

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

في كل node الـ algorithm بيجرّب كل الـ splits الممكنة على كل الـ features وبيحتفظ بالـ split اللي بيقلل الـ variance جوه الـ subsets الناتجة أكتر حاجة. وبيكرر ده لحد ما يوصل لقاعدة وقف، زي الـ maximum depth أو إن الـ node يبقى فيها samples قليلة أوي.

### مثال: أسعار العربيات المستعملة

في العربيات المستعملة، بالـ features زي الـ mileage والسن والماركة، الشجرة ممكن تبدأ تقسّم على الـ mileage: العربيات اللي الـ mileage بتاعها عالي سعرها أقل، واللي الـ mileage بتاعها قليل سعرها أعلى. وبعدين تقسّم أكتر على السن أو الماركة عشان تظبط التنبؤ. وكل leaf بتتوقع متوسط أسعار العربيات اللي فيها.

## الـ leaf بتتوقع إيه؟

الـ leaf فيها مجموعة من أمثلة الـ training، والتنبؤ هو متوسط قيم الـ target بتاعتهم. مثلاً، لو الـ leaf فيها خمس بيوت أسعارهم $200,000 و $220,000 و $210,000 و $230,000 و $240,000، بيت جديد يقع في الـ leaf دي هيتوقع سعره $220,000 — المتوسط. المتوسط ده بينعّم الفروق الفردية وبيدي تنبؤ ثابت.

الرسمة اللي تحت بتوضح الفكرة: التنبؤ ثابت جوه كل leaf وبيقفز عند نقاط الـ split. عشان كده تنبؤات الـ regression tree بتبقى piecewise constant.

![](../Charts/chart-regtree.png)

## الـ overfitting والـ pruning

زي الـ classification trees، الـ regression trees بتعمل overfit لو كبرت أوي: بتحفظ الـ training data بما فيها الـ noise، وبتعمّم وحش. عشان نمنع ده، بنستخدم الـ pruning: نحدد الـ maximum depth، أو نطلب أقل عدد samples في كل leaf، أو نستخدم الـ cost-complexity pruning. النتيجة شجرة أبسط وأداؤها أحسن على الداتا اللي مشافتهاش.

## المميزات والعيوب

المميزات: سهلة في التفسير، بتتعامل مع الداتا الـ numerical والـ categorical، بتلقط العلاقات الـ non-linear، ومحتاجة data preprocessing قليل.

العيوب: بتميل للـ overfitting، حساسة للتغييرات الصغيرة في الداتا، والتنبؤات piecewise constant — الموديل بيدي نفس القيمة لكل الـ instances اللي في الـ leaf، فمش بيقدر يتبع trend ناعم.

## الكود (sklearn)

```python
from sklearn.tree import DecisionTreeRegressor

reg = DecisionTreeRegressor(max_depth=4)
reg.fit(X_train, y_train)
predictions = reg.predict(X_test)
```

الفيديو بيستخدم dataset عربيات مستعملة عشان يتوقع الأسعار من features زي الـ mileage والسن.

> [!tip]- تلميح
> الـ regression tree يقدر يتنبأ بس بالقيم اللي شافها كمتوسطات في الـ leaves — عمره ما هيتنبأ بسعر أعلى من متوسط أغلى leaf، فالـ extrapolation برّه نطاق الـ training بيبقى وحش.

## جرّب بنفسك

1. في leaf فيها بيوت أسعارهم $200,000 و $220,000 و $210,000 و $230,000 و $240,000. الشجرة هتتوقع إيه لبيت جديد في الـ leaf دي؟
2. ليه الـ regression tree بيستخدم الـ MSE كـ split criterion بدل الـ Gini impurity؟

## لينكات

- اللي قبله: [[02 - Decision Trees - عربي]]
- اللي بعده: [[04 - Supervised Learning with SVMs - عربي]]
