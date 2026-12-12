# الـ Clustering Strategies and Real-World Applications

الكورس: Machine Learning with Python — الأسبوع 4: Building Unsupervised Learning Models
الفيديو 1 من 5 (7 دقايق) — النسخة الإنجليزي: [[01 - Clustering Strategies and Real-World Applications]]

## الفكرة باختصار

الـ clustering هو unsupervised technique: بيجمّع الـ data points في clusters حسب التشابه بينها، من غير أي labels تقوله الإجابة الصح. بيشتغل بـ feature واحدة أو features كتير. استخداماته المشهورة: تحديد أنواع الموسيقى، تقسيم مجموعات المستخدمين، تحليل شرائح السوق.

## الـ clustering مقابل الـ classification

خد dataset فيه بيانات عملاء تاريخية وحالة التعثر في القروض (loan default). الـ classification هو supervised: الـ decision tree بيتعلم من التاريخ المُصنّف عشان يتوقع إذا كان عميل جديد هيتعثر ولا لأ. الـ clustering بيعمل حاجة شبه كده بس بداتا من غير labels: موديل k-means بيقسّم العملاء المتشابهين في الخصائص لثلاثة clusters، من غير ما يعرف أصلاً مين تعثر — المعلومة دي مش متاحة ليه ومش جزء من تصميمه.

## الـ clustering بيستخدم في إيه؟

- الـ exploratory data analysis: اكتشاف التجميعات الطبيعية، زي تقسيم العملاء (customer segmentation) عشان تسويق مستهدف.
- الـ pattern recognition: تجميع الحاجات المتشابهة، زي الـ image segmentation لاكتشاف المشاكل الطبية.
- الـ anomaly detection: الـ outliers بيبانوا بعيد عن الـ clusters، وده بيساعد في اكتشاف الاحتيال أو أعطال المعدات.
- الـ feature engineering: إنشاء features جديدة أو تقليل الـ dimensionality، وده بيحسّن أداء الموديل وقابليته للتفسير.
- الـ data summarization: استبدال points كتير بعدد صغير من الـ cluster centers الممثلة. ده بيقلل حجم الداتا كمان، ومفيد في ضغط الصور.
- تحديد الـ features المهمة اللي بتفرّق بين الـ clusters.

## العائلات الثلاثة للـ clustering

- الـ partition-based: بيقسّم الداتا لمجموعات مش متداخلة. أشهر طريقة هي الـ k-means، اللي بيلاقي k clusters بأقل variance. فعّال وبيكبر كويس مع الـ datasets الكبيرة.
- الـ density-based: بيبني clusters بأي شكل، فمناسب للـ clusters غير المنتظمة والداتا اللي فيها noise. مثال: DBSCAN.
- الـ hierarchical: بينظّم الداتا في شجرة clusters متداخلة، بتتعرض في صورة dendrogram. الـ algorithms الأساسيين هم الـ agglomerative (بيدمج الـ clusters) والـ divisive (بيقسّمها). بديهي وفعّال مع الـ datasets الصغيرة والمتوسطة.

شكل الداتا هو اللي بيحدد أنهي عيلة تنفع. على نصّين دايرة متشابكين (make_moons من sklearn)، الـ partition-based بيتعثر وبيقطع الأشكال بحد شبه مستقيم، بينما الـ density-based بيمشي ورا المنحنيات وبيفصلهم:

![](../Charts/chart-moons-compare.png)

## الـ hierarchical clustering والـ dendrogram

رسم من علماء أحياء في UCLA بيعرض بيانات جينية لأكتر من 900 كلب من 85 سلالة و200 ذئب رمادي بري، اتحللت بـ 48,000 علامة جينية. الـ hierarchical clustering بيجمّع الحيوانات حسب التشابه الجيني في هيكل شبه الشجرة، وكل node هي cluster من clusters أصغر.

فيه استراتيجيتين لبناء الشجرة:

- الـ divisive (من فوق لتحت، top-down): نبدأ بكل الـ observations في root cluster واحدة، وبعدين نقسّمها لـ child clusters أصغر.
- الـ agglomerative (من تحت لفوق، bottom-up): كل observation تبدأ cluster لوحدها، والـ clusters المتشابهة تندمج في parent clusters أكبر.

## الـ agglomerative clustering بيشتغل إزاي؟

1. اختار metric لقياس المسافة بين الـ clusters، زي المسافة بين الـ centroids بتاعتها.
2. ابدأ بـ N clusters، كل واحدة فيها data point واحدة.
3. احسب الـ distance matrix: مصفوفة n × n فيها المسافات d(i, j) بين كل زوج points.
4. كرر لحد ما توصل لعدد الـ clusters اللي عايزه، أو كله يبقى cluster واحدة: ادمج أقرب اتنين clusters، وبعدين حدّث الـ distance matrix بالمسافات الجديدة.

الـ divisive clustering هو الصورة المعكوسة: ابدأ بالـ dataset كلها كـ cluster واحدة، قسّمها لـ clusters أصغر حسب التشابه، وكمّل تقسيم كل cluster لاتنين لحد ما توصل لشرط توقف (زي حد أدنى لحجم الـ cluster).

## مثال: ست مدن كندية

عايزين نجمّع ست مدن في كندا حسب المسافات بينهم. نبدأ بستة clusters، واحدة لكل مدينة. الـ distance matrix بيبين إن Montreal و Ottawa هما الأقرب، فبيندمجوا الأول في cluster اسمها Ottawa–Montreal، والمصفوفة بتتحدّث بالمسافات للـ cluster الجديدة (بتتحسب كنقطة المنتصف بين المدينتين). بعدها Ottawa–Montreal و Toronto هما الأقرب، فبيتكوّن cluster اسمها Toronto–Ottawa–Montreal. وبعدين Vancouver و Edmonton بيندمجوا، وهكذا لحد ما كله يبقى cluster واحدة. الـ dendrogram بيعرض تاريخ الدمج كله:

![](../Charts/chart-dendrogram.png)

## الكود (sklearn)

```python
from sklearn.cluster import KMeans, AgglomerativeClustering

kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
labels = kmeans.fit_predict(X)

agg = AgglomerativeClustering(n_clusters=3)
labels = agg.fit_predict(X)
```

> [!tip]- تلميح
> مفيش labels يعني مفيش accuracy score. احكم على الـ clustering من إن المجموعات ليها معنى للمشكلة — وبمقاييس زي الـ silhouette اللي هتيجي في الفيديو الجاي.

## جرّب بنفسك

1. بنك عنده بيانات عملاء بس مفيش سجل مين تعثر. تقسيم العملاء ده clustering ولا classification، وليه؟
2. في مثال المدن الكندية، أنهي مدينتين اندمجوا الأول، والأسلوب المستخدم agglomerative ولا divisive؟

## لينكات

- اللي بعده: [[02 - K-means and More on K-means - عربي]]
