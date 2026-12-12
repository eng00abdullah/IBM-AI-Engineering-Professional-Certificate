# الـ DBSCAN and HDBSCAN Clustering

الكورس: Machine Learning with Python — الأسبوع 4: Building Unsupervised Learning Models
الفيديو 3 من 5 (6 دقايق) — النسخة الإنجليزي: [[03 - DBSCAN and HDBSCAN Clustering]]

## الفكرة باختصار

DBSCAN اختصار Density-Based Spatial Clustering of Applications with Noise. بدل الـ centroids، هو بيدور على مناطق متصلة كثافتها عالية نسبياً. يقدر يكتشف clusters بأي شكل أو حجم أو كثافة، وبيفرّق بين الـ points اللي تنتمي لـ cluster واللي المفروض تتسمى noise. عشان كده مفيد لما الداتا فيها noise أو outliers، أو لما متعرفش عدد الـ clusters من الأول.

الطرق الـ centroid-based زي الـ k-means بتنتج clusters كروية محدبة وبتسند كل point لـ cluster — حتى الـ outlier اللي مش لايق في حتة بيتحشر في واحدة بالعافية. الأنماط الحقيقية ممكن تكون أشكال عشوائية، وأشكال جوه أشكال، وفيها noise. الـ density-based clustering بيتعامل مع الحالات دي.

## DBSCAN بيشتغل إزاي؟

بتختار اتنين parameters:

- epsilon (eps): نصف قطر الـ neighborhood بتاعة كل point.
- min_samples (n): أقل عدد points عايزه جوه الـ neighborhood.

وبعدين كل point بتتصنف واحد من ثلاثة أنواع:

- core point: على الأقل n points (بما فيها هي نفسها) جوه الـ epsilon neighborhood بتاعتها. الـ core points هي النقط المحورية بتاعة الـ clusters.
- border point: جوه الـ neighborhood بتاعة core point، بس معندهاش جيران كفاية تبقى core هي نفسها. الـ border points بتنضم لـ cluster الـ core point بتاعتها بس اتصالها أقل كثافة.
- noise point: معزولة عن كل neighborhoods الـ core points. مش بتنتمي لأي cluster.

الـ clusters بتكبر من الـ core points وبتضم جيرانها. DBSCAN مش iterative: بيكبّر الـ clusters في مرة واحدة ومبيحدّثش أي label بعد ما يتحط. وأي حاجة تفضل من غير إسناد في الآخر تبقى noise.

أنواع الـ points الثلاثة على نصّين الدايرة (n = 4): core points في النص الكثيف، border points على الأطراف، و noise متبقية:

![](../Charts/chart-dbscan-points.png)

في محاكاة الفيديو خطوة بخطوة على نصّين الدايرة، كل الـ points بتبدأ سودا (متعاملة كـ noise). بعدين أغلب نص دايرة بيتلون أزرق، وبعدين أغلب النص التاني برتقالي، وفي الآخر بتظهر cluster تالتة صغيرة خضرا معزولة عن الباقي. الـ points السودا المتبقية هي الـ noise اللي DBSCAN حددها.

## HDBSCAN: DBSCAN من غير صداع الـ epsilon

الـ HDBSCAN هو نسخة hierarchical من DBSCAN. أقل حساسية للـ noise والـ outliers، ومش محتاج تختار epsilon radius. الفكرة الأساسية هي الـ cluster stability: قد إيه الـ cluster بتفضل ثابتة من غير ما تتغير لما حجم الـ neighborhood يتظبط في مدى من الـ radii. الـ HDBSCAN بيقيس الـ stability عشان يلاقي radii مثالية محلياً، وده بيدي clusters أقوى وليها معنى أكتر.

من جوه هو مزيج من agglomerative و density-based clustering: كل point بتبدأ cluster لوحدها (يعني noise فعلياً)، وبعدين الـ clusters بتندمج تدريجياً في hierarchy مع خفض عتبة الكثافة. الشجرة الناتجة بتتبسط لـ condensed tree بيحتفظ بس بأكتر clusters مستقرة عبر مستويات الكثافة المختلفة.

## مثال: متاحف كندا

DBSCAN اتشغل على خطوط العرض والطول لمتاحف كندية (بيانات Statistics Canada) بـ min_samples = 3 و epsilon = 0.15 وحدة مُقاسة. لقى حوالي 10 clusters شكلهم معقول — ما عدا الشرق الكثيف، حيث الكثافة السكانية أعلى بكتير وأغلب المنطقة اتحشرت في cluster واحدة. epsilon واحدة ثابتة متنفعش للمناطق المتناثرة والكثيفة مع بعض.

الـ HDBSCAN، اتشغل بـ min_samples = 10 و minimum cluster size = 3، بيظبط حجم الـ neighborhood حسب الكثافة المحلية. لقى clusters مميزة أكتر، وفرّق بين مجموعات points متصلة واقعة على منحنيات، وادى تفاصيل أكتر بكتير في الشرق الكثيف. النتيجة أكثر تماسكاً وأقل noise. بتظبيط الـ parameters بتوازن بين ثلاثة حاجات: تقليل الـ outliers، والتقاط التفاصيل، والتحكم في عدد الـ clusters.

## الكود (sklearn)

```python
from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.3, min_samples=5)
labels = db.fit_predict(X)
# label -1 يعني noise
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)
```

الـ HDBSCAN موجود في sklearn برضه (`from sklearn.cluster import HDBSCAN`)، والـ parameter الأساسي بتاعه هو `min_cluster_size` بدل الـ epsilon.

> [!tip]- تلميح
> نتيجة DBSCAN معتمدة جداً على eps: صغيرة أوي وكل حاجة تبقى noise، كبيرة أوي والـ clusters المنفصلة تندمج في واحدة. لو الكثافات بتختلف كتير عبر الداتا بتاعتك، دي بالظبط الحالة اللي HDBSCAN اتعمل عشانها.

## جرّب بنفسك

1. point عندها 3 جيران جوه epsilon، والـ min_samples = 5، بس هي واقعة جوه neighborhood بتاعة core point. دي core ولا border ولا noise؟
2. ليه DBSCAN حشر شرق كندا الكثيف في cluster واحدة بينما HDBSCAN قسّمه؟

## لينكات

- اللي قبله: [[02 - K-means and More on K-means - عربي]]
- اللي بعده: [[04 - Clustering, Dimension Reduction, and Feature Engineering - عربي]]
