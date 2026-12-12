# Cheat Sheet - Week 04: Building Unsupervised Learning Models

## أساسيات الـ clustering

- Unsupervised: تجميع الـ points حسب التشابه، من غير labels.
- الـ classification بيتعلم من داتا مُصنّفة؛ الـ clustering بيلاقي أنماط في داتا من غير labels (زي تقسيم العملاء لثلاثة clusters من غير ما يعرف مين تعثر).
- الاستخدامات: exploratory analysis / تقسيم العملاء، pattern recognition (image segmentation)، اكتشاف الـ anomaly والاحتيال، feature engineering، تلخيص الداتا وضغطها (استبدال الـ points بـ cluster centers)، إيجاد الـ features المميزة.

## العائلات الثلاثة

- Partition-based: مجموعات مش متداخلة، أقل variance. مثال: k-means. فعّال وبيكبر مع الـ big data.
- Density-based: clusters بأي شكل، بيتعامل مع الـ noise. مثال: DBSCAN.
- Hierarchical: شجرة clusters متداخلة (dendrogram). الـ agglomerative بيدمج من تحت لفوق، والـ divisive بيقسّم من فوق لتحت. كويس للداتا الصغيرة والمتوسطة.
- اختبار الشكل: على نصّين دايرة make_moons، الـ partition-based بيقطع عبر الأشكال؛ والـ density-based بيمشي ورا المنحنيات.
- مثال جينات الكلاب: أكتر من 900 كلب، 85 سلالة، 200 ذئب، 48,000 علامة، شجرة hierarchical.
- المدن الكندية: Montreal + Ottawa بيندمجوا الأول، وبعدين Toronto تنضم، وبعدين Vancouver + Edmonton.

## K-means

- Iterative, centroid-based. k = عدد الـ clusters، انت بتختاره.
- الخطوات: اختار k centroids عشوائية -> اسند كل point لأقرب centroid -> حرّك الـ centroid لمتوسط الـ cluster -> كرر لحد ما الـ centroids تثبت (convergence؛ تجربة الفيديو وصلت له من iteration 3).
- الهدف: تقليل إجمالي الـ within-cluster variance.

$$
\sum_{i=1}^{k} \sum_{x \in C_i} \lVert x - \mu_i \rVert^2
$$

- k أكبر: clusters أصغر، تفاصيل أكتر. k أصغر: clusters أكبر، تفاصيل أقل.
- بيفترض clusters محدبة ومتقاربة الحجم. بيتعثر مع الـ clusters غير المتوازنة (200 قدام 10 points: الـ centroid الصغير بينجرف وبياكل الـ cluster الكبيرة)، والأشكال غير المحدبة، والـ noise/outliers.
- تجارب الـ blobs: std 1 و 4 بينفصلوا كويس؛ std 15 مش مميز أصلاً، والـ k-means برضه بيرجع k clusters. k الغلط بيدمج أو بيقسّم clusters حقيقية.
- اختيار k: الـ elbow method (ارسم الـ inertia ضد k ودور على الانحناءة)، الـ silhouette analysis (cohesion ضد separation)، الـ Davies-Bouldin index (متوسط التشابه مع أكتر cluster شبهها).

## DBSCAN و HDBSCAN

- DBSCAN = Density-Based Spatial Clustering of Applications with Noise. بيلاقي مناطق كثافة عالية متصلة، بأي شكل، وبيسمي الـ noise.
- الـ parameters: eps (نصف قطر الـ neighborhood)، min_samples (n).
- Core point: على الأقل n points بما فيها هي نفسها جوه eps. Border point: جوه neighborhood بتاعة core point بس مش core هي نفسها. Noise point: معزولة، label -1.
- مش iterative: مرة واحدة، والـ labels مبتتحدثش. مش محتاج تعرف عدد الـ clusters.
- متاحف كندا: DBSCAN بـ eps=0.15 و min_samples=3، حوالي 10 clusters، بس الشرق الكثيف اتحشر في واحدة.
- HDBSCAN: نسخة hierarchical من DBSCAN، مفيش eps تختاره، أقل حساسية للـ noise. بيستخدم الـ cluster stability (الاستمرارية عبر عتبات الكثافة)، والـ condensed tree بيحتفظ بأكتر clusters مستقرة. تشغيل المتاحف: min_samples=10 و min_cluster_size=3، تفاصيل أكتر في الشرق الكثيف.

## Dimension reduction + clustering + feature engineering

- قلّل الأبعاد قبل الـ clustering المعتمد على المسافة: الأبعاد العالية بتخلي الـ points متناثرة والمسافات بلا معنى.
- الـ eigenfaces: PCA على 966 وش، أعلى 150 eigenfaces كـ orthonormal basis، إسقاط، تدريب SVM. بيحتفظ بالـ features الأساسية وبيقلل الحساب.
- اسقط الـ clusters لـ 2D/3D بـ PCA / t-SNE / UMAP عشان التصور والحكم على الجودة.
- جمّع الـ features عشان تلاقي التكرار: features متشابهة في cluster واحدة، احتفظ بممثلة واحدة (feature selection). محاكاة الفيديو: 5 features، means 1/5/10، variance 1 (feature 4 variance 2)؛ features 1-3 مكررة، و k-means بـ k=3 على الـ features بيلاقيها.

## PCA ضد t-SNE ضد UMAP

- PCA: خطي، بيفترض ارتباط خطي. principal components جديدة غير مرتبطة، متعامدة، مرتبة حسب الـ variance المفسر. أول كام واحدة فيهم أغلب المعلومات، والباقي noise. سريع، preprocessing كويس.
- t-SNE: غير خطي، بيحافظ على التشابه المحلي (القريبين يفضلوا قريبين)، ممتاز لتصور الـ clusters في الصور/النصوص. مش بيكبر كويس، حساس للـ hyperparameters.
- UMAP: غير خطي، manifold graph، بيحافظ على الهيكل المحلي والعام، بيكبر أحسن من t-SNE، غالباً clustering أحسن. package لوحده: umap-learn.
- اختبار الأربعة blobs الـ 3D: PCA فصل أحسن (الـ blobs مرتبطة خطياً)؛ t-SNE فرض 4 clusters مميزة جداً؛ UMAP احتفظ بالتداخل الحقيقي بين الصفرا والبنفسجية.

## مرجع sklearn سريع

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, HDBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

KMeans(n_clusters=3, n_init=10, random_state=0)   # .inertia_ = الهدف
DBSCAN(eps=0.3, min_samples=5)                    # label -1 = noise
AgglomerativeClustering(n_clusters=3)
HDBSCAN(min_cluster_size=5)
PCA(n_components=2)                               # .explained_variance_ratio_
TSNE(n_components=2, random_state=0)
```

## لينكات

- [[01 - Clustering Strategies and Real-World Applications - عربي]]
- [[02 - K-means and More on K-means - عربي]]
- [[03 - DBSCAN and HDBSCAN Clustering - عربي]]
- [[04 - Clustering, Dimension Reduction, and Feature Engineering - عربي]]
- [[05 - Dimension Reduction Algorithms - عربي]]
