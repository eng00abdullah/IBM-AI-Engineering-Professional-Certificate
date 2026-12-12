# الـ Dimension Reduction Algorithms

الكورس: Machine Learning with Python — الأسبوع 4: Building Unsupervised Learning Models
الفيديو 5 من 5 (4 دقايق) — النسخة الإنجليزي: [[05 - Dimension Reduction Algorithms]]

## الفكرة باختصار

الـ dimension reduction algorithms بتقلل عدد الـ features في الـ dataset من غير ما تضحي بمعلومات أساسية. الداتا عالية الأبعاد صعبة في التحليل والتصور، فالـ algorithms دي بتبسّطها لموديلات الـ machine learning. الثلاثة اللي هنا — PCA و t-SNE و UMAP — بيحوّلوا الأبعاد الأصلية لـ features جديدة بدل ما يحذفوا أعمدة وخلاص.

## PCA: Principal Component Analysis

الـ PCA هو linear algorithm بيفترض إن الـ features مرتبطة خطياً. بيحوّل الـ features لمجموعة جديدة من المتغيرات غير المرتبطة اسمها principal components، وبيحتفظ بأكبر قدر ممكن من الـ variance وهو بيبسّط الداتا وبيقلل الـ noise. الـ principal components متعامدة على بعضها وبتعرّف نظام إحداثيات جديد للـ feature space. ومرتبة حسب الأهمية — قد إيه من الـ variance كل واحدة بتفسره. أول كام component غالباً فيهم أغلب المعلومات، والباقي بيمثل noise.

قد إيه variance كل component بيفسره (بيانات digits) — أول components شايلة أغلبها:

![](../Charts/chart-pca-scree.png)

## t-SNE

الـ T-Distributed Stochastic Neighbor Embedding بيرسم الـ points عالية الأبعاد في مساحة أقل أبعاداً. كويس في إيجاد الـ clusters في الداتا المعقدة اللي عايز تصوّرها في بعدين أو ثلاثة، وبيشتغل كويس مع داتا زي الصور والنصوص. بيركز على الحفاظ على تشابه الـ points القريبة من بعضها، وبيهتم أقل بالـ points البعيدة؛ والتشابه بيتقاس بالقرب، يعني المسافة بين أزواج الـ points. العيوب: t-SNE مش بيكبر كويس وحساس للـ hyperparameters بتاعته، فصعب تظبيطه.

## UMAP

الـ Uniform Manifold Approximation and Projection هو nonlinear algorithm برضه، وغالباً بيستخدم كبديل لـ t-SNE. بيبني تمثيل graph عالي الأبعاد للداتا مبني على نظرية الـ manifold، اللي بتفترض إن الداتا واقعة على manifold أقل أبعاداً مضمّن في مساحة أعلى أبعاداً. وبعدين بيحسّن graph أقل أبعاداً بيحافظ بأحسن شكل على العلاقات بين الـ points. الـ UMAP بيكبر أحسن من t-SNE وبيحافظ على الهيكل العام للداتا جنب الهيكل المحلي، وغالباً بيدي نتائج clustering أحسن من t-SNE.

## مواجهة مباشرة: أربعة blobs في 3D

الفيديو بيحاكي داتا بـ make_blobs بتاعة sklearn: أربعة clusters في ثلاثة أبعاد، مع تداخل بسيط بين الـ cluster الصفرا والبنفسجية، والاتنين التانيين منفصلين كويس. إسقاطهم لبعدين بكل algorithm:

- الـ PCA بيفصل الـ blobs بفعالية. الـ blobs موزعة طبيعياً وبتختلف بس في الـ means والـ variances، فهي مرتبطة خطياً — وده بالظبط الوضع اللي PCA اتعمل عشانه.
- الـ t-SNE بيلاقي أربعة clusters مميزة جداً وبيفصل الـ blobs كويس في الغالب، مع كام point متصنفة غلط جوه الـ cluster البنفسجية جاية من الخضرا والصفرا. الخلط ده متوقع، لأن اتنين clusters كانوا متداخلين بسيط في الداتا الأصلية.
- الـ UMAP مش بيفصل ثلاثة من الـ clusters تماماً: الصفرا والخضرا بيتداخلوا بسيط مع البنفسجية. بالنسبة للصفرا والبنفسجية ده سلوك صح، لأنهم أصلاً مكانوش منفصلين تماماً في مدخلات الـ 3D. الـ UMAP أداؤه أحسن بسيط من t-SNE هنا، لأن t-SNE فرض أربعة clusters مميزة جداً حتى حيث الداتا متداخلة فعلاً.

نفس الأربعة blobs الـ 3D مسقطة بـ PCA وبـ t-SNE:

![](../Charts/chart-pca-vs-tsne.png)

## الكود (sklearn)

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

X_pca = PCA(n_components=2).fit_transform(X)
X_tsne = TSNE(n_components=2, random_state=0).fit_transform(X)
```

الـ UMAP موجود في package لوحده (`pip install umap-learn`، وبعدين `import umap`)، مش في sklearn.

> [!tip]- تلميح
> استخدم PCA لما عايز تقليل خطي سريع تقدر كمان تغذيه لموديل تاني. واستخدم t-SNE أو UMAP لما الهدف إنك *تشوف* الـ clusters في 2D — وافتكر إن محاورهم ملهاش وحدات، فمتقراش المسافات بين الـ clusters البعيدة حرفياً أوي.

## جرّب بنفسك

1. ليه PCA اشتغل كويس أوي على الأربعة blobs، وأنهي خاصية في الـ blobs خلت ده متوقع؟
2. الـ t-SNE فصل الـ blobs الصفرا والبنفسجية المتداخلة لـ clusters مميزة جداً. ليه ده مش بالضرورة حاجة كويسة؟

## لينكات

- اللي قبله: [[04 - Clustering, Dimension Reduction, and Feature Engineering - عربي]]
