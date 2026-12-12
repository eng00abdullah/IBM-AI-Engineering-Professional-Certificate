# Practice Questions - Week 04

جاوب على كل سؤال الأول، وبعدين افتح الإجابة المطوية عشان تتأكد بنفسك.

## 1. بنك بيقسّم العملاء لثلاث مجموعات بـ k-means، من غير ما يعرف مين تعثر في قرض. ده clustering ولا classification، وليه؟

> [!note]- الإجابة
> Clustering. الداتا من غير labels — الموديل بيجمّع العملاء حسب التشابه لوحده. الـ classification هو supervised وبيتعلم من تاريخ مُصنّف، زي decision tree متدربة على حالات تعثر سابقة.

## 2. اذكر العائلات الثلاثة للـ clustering وادي مثال algorithm لكل واحدة.

> [!note]- الإجابة
> Partition-based (k-means)، و density-based (DBSCAN)، و hierarchical (agglomerative أو divisive).

## 3. على نصّين دايرة make_moons، ليه k-means بيفشل بينما DBSCAN بينجح؟

> [!note]- الإجابة
> الـ k-means هو partition-based وبيفترض clusters محدبة وكروية تقريباً، فبيقطع عبر الأشكال المنحنية. DBSCAN بيمشي ورا مناطق الكثافة العالية المتصلة، فبيتبع كل نص دايرة كـ cluster واحدة.

## 4. في مثال المدن الكندية، أنهي مدينتين اندمجوا الأول، والأسلوب agglomerative ولا divisive؟

> [!note]- الإجابة
> Montreal و Ottawa اندمجوا الأول لأنهم الأقرب في الـ distance matrix. والأسلوب agglomerative: من تحت لفوق، بيبدأ بـ cluster لكل مدينة وبيدمج أقرب زوج في كل خطوة.

## 5. اذكر خطوات algorithm الـ k-means بالترتيب.

> [!note]- الإجابة
> اختار k و centroids بداية عشوائية؛ احسب المسافات من كل point لكل centroid؛ اسند كل point لأقرب centroid ليها؛ حرّك كل centroid لمتوسط الـ points بتاعتها؛ كرر لحد ما الـ centroids تثبت (convergence) أو توصل لأقصى عدد iterations.

## 6. الـ k-means بيقلل إيه، رياضياً؟

> [!note]- الإجابة
> إجمالي الـ within-cluster variance: مجموع مربعات المسافات من كل point للـ centroid بتاعة الـ cluster بتاعتها عبر كل الـ clusters، $\sum_i \sum_{x \in C_i} \lVert x - \mu_i \rVert^2$. في sklearn القيمة دي اسمها `inertia_`.

## 7. cluster فيها 200 point وتانية فيها 10. إيه اللي بيبوظ في k-means، وليه؟

> [!note]- الإجابة
> الـ k-means بيفترض إن الـ clusters فيها تقريباً نفس عدد الـ points. الـ centroid بتاع الـ cluster الصغيرة بينجرف ناحية الـ cluster الكبيرة وبيستهلك الـ points بتاعتها تدريجياً، فالتقسيم بيطلع غلط رغم إن أول iteration شكلها كان كويس.

## 8. ثلاثة blobs الـ standard deviation بتاعها 15 ومتداخلة تماماً، بس k-means بـ k = 3 برضه بيرجع ثلاثة clusters. ده بيعلمك إيه؟

> [!note]- الإجابة
> الـ k-means دايماً بيرجع بالظبط k clusters، حتى لو الداتا مفيهاش هيكل قابل للفصل. نتيجة الـ clustering مش دليل إن الـ clusters حقيقية — محتاج فحوصات زي الـ elbow method أو الـ silhouette analysis.

## 9. اذكر ثلاثة تقنيات تقريبية لاختيار k، وكل واحدة بتقيس إيه.

> [!note]- الإجابة
> الـ elbow method: ارسم الهدف (الـ inertia) ضد k ودور على الانحناءة. الـ silhouette analysis: قد إيه الـ point شبه الـ cluster بتاعتها (cohesion) مقارنة بالـ clusters التانية (separation). الـ Davies-Bouldin index: متوسط نسبة تشابه كل cluster مع أكتر cluster شبهها.

## 10. في DBSCAN بـ min_samples = 5، point عندها 3 جيران جوه eps وواقعة جوه neighborhood بتاعة core point. دي أنهي نوع point؟

> [!note]- الإجابة
> Border point. معندهاش جيران كفاية (5 بما فيها هي نفسها) تبقى core point، بس بتنتمي لـ cluster الـ core point. والـ point المعزولة عن كل neighborhoods الـ core تبقى noise (label -1).

## 11. DBSCAN على متاحف كندا حشر الشرق الكثيف في cluster واحدة. ليه، و HDBSCAN بيصلح ده إزاي؟

> [!note]- الإجابة
> DBSCAN بيستخدم epsilon واحدة ثابتة للـ dataset كلها، ودي متنفعش للمناطق المتناثرة والكثيفة مع بعض. HDBSCAN بيتكيف مع الكثافة المحلية باستخدام الـ cluster stability عبر عتبات الكثافة، فبيقسّم الشرق الكثيف لـ clusters مميزة. الفيديو استخدم eps = 0.15 و min_samples = 3 لـ DBSCAN، و min_samples = 10 مع minimum cluster size = 3 لـ HDBSCAN.

## 12. في مثال الـ eigenfaces، كام eigenface اتحتفظ بيه من كام وش، وإيه اللي اتدرب على الداتا المسقطة؟

> [!note]- الإجابة
> أعلى 150 eigenfaces من 966 وش، مكوّنين orthonormal basis. الوشوش اتسقطت على الـ basis ده واتدرب SVM عشان يتعرف عليها.

## 13. خمسة features الـ means بتاعتها 1 و 5 و 10؛ والـ features من 1 لـ 3 متطابقة إحصائياً تقريباً. k-means بـ k = 3 على الـ features بيحط 1 لـ 3 في cluster واحدة. تعمل إيه بعد كده، والتقنية دي اسمها إيه؟

> [!note]- الإجابة
> احتفظ بواحدة بس من features 1 لـ 3 واحذف المكررة. تجميع الـ features لإزالة التكرار هو feature selection، جزء من الـ feature engineering (وشكل من الـ dimension reduction).

## 14. ليه PCA غلب t-SNE على الأربعة blobs الـ 3D، وإمتى تختار t-SNE أو UMAP بدلاً منه؟

> [!note]- الإجابة
> الـ blobs موزعة طبيعياً وبتختلف بس في الـ mean والـ variance، فهي مرتبطة خطياً — وده بالظبط اللي PCA الخطي بيفترضه. اختار t-SNE أو UMAP للهيكل غير الخطي وتصور الـ clusters في 2D؛ و UMAP كمان بيحافظ على الهيكل العام وبيكبر أحسن من t-SNE.
