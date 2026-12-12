# الـ Clustering, Dimension Reduction, and Feature Engineering

الكورس: Machine Learning with Python — الأسبوع 4: Building Unsupervised Learning Models
الفيديو 4 من 5 (4 دقايق) — النسخة الإنجليزي: [[04 - Clustering, Dimension Reduction, and Feature Engineering]]

## الفكرة باختصار

الـ clustering والـ dimension reduction والـ feature engineering تقنيات بتكمل بعضها. مع بعض بيحسّنوا أداء الموديل وجودته وقابليته للتفسير:

- الـ clustering بيساعد في اختيار وإنشاء الـ features، وبيدعم الـ dimension reduction عشان الكفاءة وقابلية التوسع.
- الـ dimension reduction بيبسّط تصوّر الـ clustering عالي الأبعاد، وبيساعد الـ feature engineering، وبيقلل عدد الـ features اللي الموديل محتاجها.

## الـ dimension reduction قبل الـ clustering

الـ dimension reduction غالباً خطوة preprocessing قبل الـ clustering. الداتا عالية الأبعاد صعبة على الـ algorithms المعتمدة على المسافة زي k-means و DBSCAN: كل ما الأبعاد تزيد، الحجم بيتمدد بسرعة، والـ points بتبقى متناثرة وأقل تشابهاً، وبتحتاج داتا أكتر بكتير عشان تملى الفجوات. تقليل الأبعاد الأول بـ PCA أو t-SNE أو UMAP بيبسّط الهيكل وبيحسّن نتيجة الـ clustering.

## مثال: الـ eigenfaces للتعرف على الوشوش

بيتعمل PCA على dataset وشوش من غير labels، وبيستخرج أعلى 150 eigenfaces من إجمالي 966 وش. الـ 150 eigenfaces دول بيكوّنوا orthonormal basis للـ feature space بتاع الوشوش. الوشوش بتتسقط على الـ basis ده، وبيتدرب SVM على الـ features المسقطة عشان يتعرف على الوشوش — وبيتوقع 12 وش صح في توضيح الفيديو. الفكرة: الـ dimension reduction بيحتفظ بالـ features الأساسية لتحديد الوشوش وبيقلل الحمل الحسابي.

## تصوّر clusters مش شايفها

نتائج الـ clustering مينفعش تتصور مباشرة بعد ثلاثة أبعاد. الـ dimension reduction بيسقط الـ clusters لبعدين أو ثلاثة عشان تقدر ترسم scatter plots وتحكم على جودة الـ clustering بصرياً. تقليل الأبعاد غالباً بيخلي الـ clusters أسهل في التفسير، وبيكشف أنماط كانت مخفية في المساحة الأعلى أبعاداً.

## تجميع الـ features عشان اختيار الـ features

الـ clustering ممكن يتطبق على الـ features، مش بس على الـ observations. لو جمّعت الـ features المتشابهة أو المرتبطة، كل cluster هتبقى مجموعة features شايلة معلومات مكررة. اختار feature ممثلة واحدة من كل cluster وهتقلل عدد الـ features وانت محافظ على المعلومات القيمة. الـ clusters ممكن كمان تلمّح لحركات feature engineering: لو الداتا فيها subgroups مميزة، تفاعلات معينة بين الـ features أو تحويلات ممكن تفيد الموديل التنبؤي.

محاكاة الفيديو: خمسة features مولدة من توزيعات طبيعية بثلاثة means مختلفة (1 و 5 و 10) و variance = 1، ما عدا feature 4 اللي الـ variance بتاعها 2. الـ features من 1 لـ 3 متشابهة إحصائياً جداً، بنفس الـ mean والـ variance، بينما feature 4 و 5 بارزين:

![](../Charts/chart-feature-clusters.png)

تشغيل k-means على الـ features نفسها (مش قيم الداتا) بـ k = 3 بيجمّعها صح. Cluster 1 فيها الـ features المكررة، فلو هتعمل modeling هتختار واحدة بس منهم. ده هو الـ feature selection كجزء من الـ feature engineering — وهو كمان شكل من أشكال الـ dimension reduction.

## الكود (sklearn)

```python
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# قلّل الأول، وبعدين جمّع
X_reduced = PCA(n_components=10).fit_transform(X)
labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X_reduced)
```

> [!tip]- تلميح
> المسافة بتفقد معناها في الأبعاد العالية جداً — كل حاجة بتبان بعيدة عن كل حاجة. لو k-means أو DBSCAN ادوك نتيجة مهروسة على داتا عريضة، قلّل الأبعاد الأول وبعدين اعمل clustering.

## جرّب بنفسك

1. في مثال الـ eigenfaces، كام eigenface اتحتفظ بيه، من كام وش، وأنهي classifier اتدرب فوقيه؟
2. الـ features من 1 لـ 3 وقعوا في cluster واحدة. تعمل إيه فيهم قبل الـ modeling، وليه؟

## لينكات

- اللي قبله: [[03 - DBSCAN and HDBSCAN Clustering - عربي]]
- اللي بعده: [[05 - Dimension Reduction Algorithms - عربي]]
