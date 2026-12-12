# الـ K-means and More on K-means

الكورس: Machine Learning with Python — الأسبوع 4: Building Unsupervised Learning Models
الفيديو 2 من 5 (7 دقايق) — النسخة الإنجليزي: [[02 - K-means and More on K-means]]

## الفكرة باختصار

الـ k-means هو iterative, centroid-based clustering algorithm. بيقسّم الداتا لـ k clusters مش متداخلة، و k دي parameter انت بتختاره. الـ clusters بتتبني بحيث يكون الـ variance حوالين الـ centroids بتاعتها أقل ما يمكن، والاختلاف بين الـ clusters أكبر ما يمكن. الـ centroid بتاع أي cluster هو متوسط أماكن كل الـ points اللي فيها، والـ points الأقرب لـ centroid بتنتمي للـ cluster بتاعته. k أكبر يعني clusters أصغر وتفاصيل أكتر؛ k أصغر يعني clusters أكبر وتفاصيل أقل.

ثلاثة blobs لقاهم الـ k-means بـ k = 3، والـ centroids متعلمة بـ X حمرا:

![](../Charts/chart-kmeans-centroids.png)

## الـ algorithm بيشتغل إزاي؟

1. التهيئة: اختار k، واختار عشوائياً k أماكن بداية للـ centroids (ممكن تكون data points أو points تانية من الـ feature space).
2. احسب المسافة من كل point لكل centroid.
3. اسند كل point للـ cluster صاحبة أقرب centroid.
4. حدّث كل centroid لمتوسط الـ points بتاعة الـ cluster بتاعته.
5. كرر الخطوات 2–4 لحد ما أماكن الـ centroids تثبت أو توصل لأقصى عدد iterations.

في تجربة الفيديو، اتنين clusters دائريين (أحمر وأزرق) بيبدأوا بـ centroidين دهبي عشوائيين. مع كل iteration الـ centroids بتقرب من أماكنها النهائية؛ الـ iteration 3 و 4 متطابقين، فالـ k-means وصل للـ convergence من الـ iteration 3. فيه كام point اتصنفوا غلط في الآخر، بس الفصل عموماً كويس.

الهدف اللي الـ k-means بيقلله هو الـ within-cluster variance لكل الـ clusters مع بعض — مجموع مربعات المسافات من كل point للـ centroid بتاعها:

$$
\sum_{i=1}^{k} \sum_{x \in C_i} \lVert x - \mu_i \rVert^2
$$

## إمتى الـ k-means بيتعثر؟

- الـ clusters غير المتوازنة: في تجربة الفيديو، الـ cluster الحمرا فيها 200 point والزرقا 10 بس. أول iteration شكلها كويس، بس بعدها الـ centroid بتاع الـ cluster الصغيرة بينجرف ناحية الـ cluster الكبيرة، والـ cluster بتاعته بتفضل تاكل points أكتر وأكتر من الـ cluster الكبيرة.
- الأشكال غير المحدبة: الـ k-means بيفترض إن الـ clusters محدبة (convex — أي خط بين نقطتين جوه الـ cluster يفضل جواها) وفيها تقريباً نفس عدد الـ points.
- الـ noise والـ outliers: الـ variance حساس للـ outliers، فالـ k-means أداؤه بيبقى وحش لما الداتا فيها noise.

حالة عدم التوازن — 200 point قدام 10:

![](../Charts/chart-kmeans-imbalanced.png)

وبما إنه partition-based algorithm، الـ k-means فعّال وبيكبر كويس مع الـ big data.

## تجارب: انتشار الـ blobs و k الغلط

ثلاثة datasets من make_blobs بتاعة sklearn، كل واحدة فيها ثلاثة blobs، بس الـ standard deviation بيزيد من 1 لـ 4 لـ 15. بـ k = 3، الـ k-means بيفصل الـ blobs كويس عند standard deviation 1 و 4؛ وحيث ما الـ blobs بتتداخل، الـ clusters بيبقى فيها أخطاء. عند standard deviation 15 الـ blobs مش باينة أصلاً ومفيش clustering algorithm يقدر يفكها — بس الـ k-means برضه بيرجع ثلاثة clusters، لأن ده اللي اتقاله يعمله. وكل ما الانتشار يكبر، الـ centroids اللي الـ k-means بيلاقيها بتقرب من بعضها.

طب لو k مختلفة عن العدد الحقيقي للـ classes؟ بـ k = 2 على ثلاثة blobs: عند standard deviation 1، الـ k-means بيتعرف على blob واحدة صح وبيدمج الاتنين التانيين في cluster واحدة، والـ centroid بتاعها بينهم. نفس الحكاية عند standard deviation 4. وعند 15 بيفرض اتنين clusters على داتا مش مميزة أصلاً. ولما k تبقى أكبر من اللازم النتائج بتبقى غير مقبولة برضه. اختيار k مهم.

## إزاي تختار k؟

اختيار k صعب مع الداتا المعقدة، بس ممكن لما الداتا قابلة للفصل (separable). في بعدين أو ثلاثة تقدر تشوف الفصل بعينك؛ في أبعاد أعلى مش هتعرف تصوّرها مباشرة، بس الـ scatter plots بين أزواج المتغيرات ممكن تديلك فكرة. تقنيات تقريبية للحكم على قيمة k معينة:

- الـ silhouette analysis: بيقيس قد إيه الـ point شبه الـ cluster بتاعته (cohesion) مقارنة بالـ clusters التانية (separation).
- الـ elbow method: ارسم هدف الـ k-means (الـ inertia) عند أعداد مختلفة من الـ clusters ودور على الانحناءة.
- الـ Davies-Bouldin index: بيقيس متوسط نسبة تشابه كل cluster مع أكتر cluster شبهها.

الـ elbow method على ثلاثة blobs — الـ inertia بينزل بسرعة لحد k = 3 وبعدين بيبطأ:

![](../Charts/chart-elbow.png)

## الكود (sklearn)

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
labels = kmeans.fit_predict(X)
print(kmeans.inertia_)            # الهدف: الـ within-cluster variance
print(silhouette_score(X, labels))
```

> [!tip]- تلميح
> الـ k-means دايماً بيرجع بالظبط k clusters، حتى لو الداتا مفيهاش هيكل حقيقي. النتيجة مش دليل إن الـ clusters حقيقية — اتأكد بالـ elbow أو الـ silhouette الأول.

## جرّب بنفسك

1. في التجربة، الـ iteration 3 و 4 شكلهم متطابق. ده معناه إيه، وبيتسمى إيه؟
2. الداتا بتاعتك فيها cluster ضخمة و cluster صغيرة جداً. ليه ممكن الـ k-means يقسّم الضخمة برضه؟

## لينكات

- اللي قبله: [[01 - Clustering Strategies and Real-World Applications - عربي]]
- اللي بعده: [[03 - DBSCAN and HDBSCAN Clustering - عربي]]
