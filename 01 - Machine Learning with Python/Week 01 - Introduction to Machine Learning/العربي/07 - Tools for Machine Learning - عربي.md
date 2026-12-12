# أدوات الـ Machine Learning

الكورس: Machine Learning with Python — الأسبوع 1: Introduction to Machine Learning
الفيديو 7 من 8 (8 دقايق) — النسخة الإنجليزي: [[07 - Tools for Machine Learning]]

## الفكرة باختصار

الـ machine learning محتاج صندوق أدوات كامل: لغات ومكتبات وبيئات تطوير ومنصات سحابية. اختيار الأداة الصح بيعتمد على المشكلة وحجم الداتا والفريق والموديل هيتنشر فين.

## لغات البرمجة

- بايثون: الأشهر، بسيطة ومقروءة وليها منظومة مكتبات ضخمة.
- R: مشهورة في التحليل الإحصائي.
- Java: بتستخدم في تطبيقات الشركات الكبيرة.
- Julia: معروفة بسرعتها في الحوسبة العددية.

## مكتبات بايثون

| المكتبة | بتعمل إيه |
| ---- | ---- |
| NumPy | حوسبة عددية ومصفوفات كبيرة متعددة الأبعاد |
| pandas | معالجة وتحليل الداتا و DataFrames للداتا المنظمة |
| Matplotlib | رسم بياني ثابت ومتحرك وتفاعلي |
| Seaborn | رسوم إحصائية عالية المستوى مبنية على Matplotlib |
| scikit-learn | ML كلاسيكي: classification و regression و clustering و dimensionality reduction |
| TensorFlow | إطار deep learning من جوجل |
| PyTorch | إطار deep learning من Meta، مرن وسهل |
| Keras | API عالية المستوى للشبكات العصبية فوق TensorFlow |

## بيئات التطوير

- Jupyter Notebooks: بيئة تفاعلية على الويب فيها كود حي ومعادلات ورسوم ونص. ممتازة للاستكشاف والنماذج الأولية.
- Google Colab: Jupyter سحابي مع GPUs و TPUs مجانية.
- Visual Studio Code: محرر كود مشهور مع إضافات بايثون و ML.

## المنصات السحابية

- AWS: SageMaker لبناء وتدريب ونشر الموديلات.
- Microsoft Azure: Azure Machine Learning.
- Google Cloud Platform: Vertex AI، منصة موحدة لموديلات الـ ML.

## نختار الأداة الصح إزاي؟

- نوع المشكلة: scikit-learn للـ classification والـ regression، و TensorFlow أو PyTorch للـ deep learning.
- حجم الداتا: الداتا الكبيرة ممكن تحتاج أدوات موزعة زي Apache Spark.
- خبرة الفريق: اختار أدوات الفريق يعرف يستخدمها كويس.
- متطلبات النشر: سحابة ولا على أجهزة الشركة.

## أمثلة من الفيديو

- تصنيف بسيط وداتا صغيرة: بايثون + scikit-learn + Jupyter Notebooks.
- تصنيف صور (deep learning): TensorFlow أو PyTorch + Google Colab عشان الـ GPU.
- معالجة داتا ضخمة: Apache Spark + بايثون.
- نشر في الإنتاج: Docker + Kubernetes + منصة سحابية زي AWS أو Azure.

> [!tip]- تلميح
> النجاح مش إنك تعرف كل الأدوات، النجاح إنك تعرف تستخدم الأدوات الصح عشان تحل المشكلة. اتعلم stack واحدة كويس قبل ما تجمع أدوات أكتر.

## جرّب بنفسك

1. عندك داتا صغيرة ومشكلة classification. هتختار أنهو أدوات؟
2. ليه ممكن تستخدم Google Colab بدل اللابتوب بتاعك في مهمة deep learning؟

## لينكات

- اللي قبله: [[06 - Data Scientist vs AI Engineer - عربي]]
- اللي بعده: [[08 - Scikit-learn Machine Learning Ecosystem - عربي]]
