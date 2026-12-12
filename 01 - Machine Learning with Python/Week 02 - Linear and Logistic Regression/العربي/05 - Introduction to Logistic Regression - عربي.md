# مقدمة عن الـ Logistic Regression

الكورس: Machine Learning with Python — الأسبوع 2: Linear and Logistic Regression
الفيديو 5 من 6 (6 دقايق) — النسخة الإنجليزي: [[05 - Introduction to Logistic Regression]]

## الفكرة باختصار

الـ logistic regression للـ classification مش للتنبؤ بأرقام. بيتنبأ باحتمال إن حاجة تنتمي لفئة معينة. مثال: من سن مريض وجنسه ومستوى الكوليسترول بتاعه، إيه احتمال إنه عنده مرض قلب؟

## Regression ولا classification؟

- الـ Regression بيتنبأ بقيمة مستمرة (سعر، حرارة، انبعاثات).
- الـ Classification بيتنبأ بفئة. ولما الـ target يبقى ثنائي (آه/لأ، 0/1)، الـ linear regression مش الأداة الصح لأن مخرجاتها مستمرة. هنا بنستخدم الـ logistic regression.

## دالة الـ Sigmoid

الـ logistic regression بياخد موديل linear ويعديه على دالة الـ sigmoid عشان يطلع احتمال بين 0 و 1.

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = \theta^T x
$$

- $\sigma(z)$ شكلها حرف S.
- لما $z = 0$، الـ $\sigma(z) = 0.5$. ولما $z$ موجب، الناتج فوق 0.5. ولما سالب، الناتج تحت 0.5.
- الناتج بيتقارن بـ threshold، غالباً 0.5: فوقه يبقى class 1، تحته يبقى class 0.

منحنى الـ sigmoid من الفيديو: على شكل حرف S، وبيعدي على 0.5 لما z = 0.

![](../Charts/chart-sigmoid.png)

## رسمة

```mermaid
flowchart LR
    A[Features x] --> B[موديل linear: z = theta^T x]
    B --> C[Sigmoid]
    C --> D[احتمال 0 - 1]
    D --> E{أكبر من 0.5؟}
    E -->|آه| F[Class 1]
    E -->|لأ| G[Class 0]
```

## الـ Decision boundary

الـ decision boundary هو الخط (أو الـ hyperplane مع features أكتر) اللي بيفصل الفئتين عن بعض. الـ logistic regression بيفترض إن الداتا linearly separable: خط مستقيم واحد يقدر يفصل الفئات.

## مثال: تصنيف الأورام

الورم بيتصنف خبيث ولا حميد من features زي نصف القطر والملمس والنعومة. موديل linear regression هيبقى غلط هنا لأن الـ target فئة. الـ logistic regression بيستخدم الـ features دي عشان يتنبأ بالفئة.

## تطبيقات

هيشتري ولا لأ، عنده المرض ولا لأ، هينجح ولا يسقط في الامتحان، سبام ولا مش سبام، هيتخلف عن سداد القرض ولا لأ، العميل هيمشي ولا لأ، احتيال على الكريدت كارد ولا لأ.

> [!tip]- تلميح
> الـ logistic regression اسمه regression بس هو خوارزمية classification. الاسم جاي من إنه مبني على موديل linear regression زائد الـ sigmoid.

## جرّب بنفسك

1. ليه مينفعش نستخدم linear regression عادي عشان نتنبأ بـ آه/لأ؟
2. لو الموديل طلع 0.8، الرقم ده معناه إيه؟ وهنتنبأ بأنهي class لو الـ threshold هو 0.5؟

## لينكات

- اللي قبله: [[04 - Polynomial and Non-Linear Regression - عربي]]
- اللي بعده: [[06 - Training a Logistic Regression Model - عربي]]
