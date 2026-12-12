# الـ Evaluating Unsupervised Learning Models Heuristics and Techniques

الكورس: Machine Learning with Python — الأسبوع 5: Evaluating and Validating Machine Learning Models
الفيديو 3 من 6 (7 دقايق) — النسخة الإنجليزي: [[03 - Evaluating Unsupervised Learning Models Heuristics and Techniques]]

## الفكرة باختصار

الـ unsupervised models (الـ clustering والـ dimensionality reduction) مفيهاش labels محددة مسبقاً ولا ground truth، فالتقييم أصعب وجزئياً ذاتي. انت بتحكم على جودة الأنماط اللي الموديل لقاها: بيجمّع النقط المتشابهة كويس قد إيه، والتمثيل المختصر بيحتفظ بمعلومات قد إيه. مفيش طريقة واحدة تنفع لكل حاجة — ادمج heuristics وmetrics ومقارنات بالـ ground truth لما تكون متاحة وvisualization وخبرة المجال.

الـ stability مهمة كمان: الموديل الموثوق بيطلع clusters متشابهة على أجزاء مختلفة من الداتا أو مع تغييرات صغيرة فيها.

## طرق الحكم على جودة الـ clusters

- الـ internal metrics: بتستخدم الداتا المدخلة نفسها بس.
- الـ external metrics: بتقارن الـ clusters بالـ ground truth labels لما تكون عندك.
- الـ stability / generalizability: تتأكد من الاتساق عبر تغييرات الداتا.
- الـ visualization: scatter plots وdendrograms وإسقاطات (PCA وt-SNE وUMAP).
- الـ cluster-assisted learning: تحسين الـ clusters باستخدام تقييم supervised.
- خبرة المجال: إنسان فاهم المجال بيفسّر إذا كانت الـ clusters ليها معنى.

## الـ internal metrics

- الـ silhouette score: بيقارن الـ cohesion (الـ point قريبة قد إيه من الـ cluster بتاعتها) بالـ separation (بعيدة قد إيه عن الـ clusters التانية). بيتراوح من -1 لـ 1؛ الأعلى يعني clusters محددة أحسن.
- الـ Davies-Bouldin index: متوسط نسبة تماسك الـ cluster لبعدها عن أقرب cluster. الأقل أحسن (أميز وأكثف).
- الـ inertia (في k-means): مجموع الـ within-cluster variances. الأقل يعني clusters أكثف، بس الـ inertia دايماً بينزل كل ما تزود clusters، فهو tradeoff مش score تقلله وخلاص.

في الفيديو، k-means على blobs كثيفة ومنفصلة بوضوح بيدي متوسط silhouette score 0.84 وDavies-Bouldin index 0.22 — clustering ممتاز. على blobs مميزة بس منتشرة أكتر، الـ silhouette بينزل لـ 0.58 (مع كام coefficient سالب، بيلمّح لتصنيفات غلط) والـ Davies-Bouldin بيطلع لـ 0.6 — معقول، مش رائع. في الـ silhouette plot كل شريط هو الـ silhouette coefficients بتاعة cluster واحدة، والخط الأحمر المتقطع بيعلّم المتوسط.

الـ silhouette plot لـ blobs منفصلة كويس — شرايط عريضة ومتوسط عالي:

![](../Charts/chart-silhouette.png)

## الـ external metrics

دي محتاجة labels معروفة تقارن بيها:

- الـ adjusted Rand index: التشابه بين الـ true labels ونتائج الـ clustering، من -1 لـ 1. 1 = تطابق مثالي، 0 = clustering عشوائي، والسالب = أسوأ من العشوائي.
- الـ normalized mutual information: المعلومات المشتركة بين تعيينات الـ clusters والـ true labels، من 0 لـ 1. 1 = اتفاق مثالي، 0 = مفيش معلومات مشتركة.
- الـ Fowlkes-Mallows index: المتوسط الهندسي للـ precision والـ recall على أزواج النقط. الأعلى أحسن.

## تقييم الـ dimensionality reduction

مع PCA أو t-SNE أو UMAP، اسأل الداتا المختصرة احتفظت بمعلومات مهمة قد إيه:

- الـ explained variance ratio (في PCA): كل principal component بيلتقط variance قد إيه؛ استخدم منحنى الـ cumulative عشان تقرر محتاج كام component.
- الـ reconstruction error: الداتا الأصلية بتتبني تاني بدقة قد إيه من التمثيل المختصر. الأقل أحسن.
- الـ neighborhood preservation: العلاقات بين النقط بتعيش قد إيه بعد النزول لأبعاد أقل — مهم لطرق الـ manifold زي t-SNE وUMAP.

على داتا الـ iris، الـ PC1 لوحده تقريباً بيفصل الأنواع التلاتة، وده مستحيل تشوفه مباشرة في الأربعة features الأصليين. رسم الـ explained variance لكل component، مع منحنى الـ cumulative متقطع بالأحمر، بيوريك إن أول اتنين components مسؤولين عن معظم الـ variance والباقي مش بيضيف كتير.

الـ explained variance لكل component على iris، مع منحنى الـ cumulative:

![](../Charts/chart-pca-variance.png)

## الكود (sklearn)

```python
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score)

labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)
print(silhouette_score(X, labels))       # internal, الأعلى أحسن
print(davies_bouldin_score(X, labels))   # internal, الأقل أحسن
print(adjusted_rand_score(y_true, labels))  # external, محتاج true labels
```

> [!tip]- تلميح
> الـ internal metrics ممكن تختلف مع الواقع: silhouette score عالي بيقول بس إن الـ clusters كثيفة ومنفصلة في الـ feature space اللي اخترته. اتأكد برسم وبمعرفة المجال قبل ما تثق فيها.

## جرّب بنفسك

1. silhouette 0.84 مع Davies-Bouldin 0.22، قدام silhouette 0.58 مع Davies-Bouldin 0.6. أنهي clustering أحسن، والـ silhouette coefficients السالبة في الحالة التانية بتلمّح لإيه؟
2. منحنى الـ PCA cumulative بتاعك وصل 96% عند اتنين components. ده بيخليك تعمل إيه، وبتخسر إيه؟

## لينكات

- اللي قبله: [[02 - Regression Metrics and Evaluation Techniques - عربي]]
- اللي بعده: [[04 - Cross-Validation and Advanced Model Validation Techniques - عربي]]
