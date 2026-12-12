# الـ Polynomial والـ Non-Linear Regression

الكورس: Machine Learning with Python — الأسبوع 2: Linear and Logistic Regression
الفيديو 4 من 6 (7 دقايق) — النسخة الإنجليزي: [[04 - Polynomial and Non-Linear Regression]]

## الفكرة باختصار

الموديل الـ linear بيرسم خط مستقيم، بس الداتا الحقيقية غالباً بتبقى منحنية. الـ polynomial regression بيحل ده بإنه يضيف قوى الـ feature (زي $x^2$) كـ features زيادة. الموديل لسه linear في البارامترز بتاعته، فبنقدر نركّبه بنفس أدوات الـ linear regression.

## الـ Polynomial regression

الصورة العامة بـ feature واحدة:

$$
\hat{y} = \theta_0 + \theta_1 x + \theta_2 x^2 + \theta_3 x^3 + ...
$$

- درجة الـ polynomial بتحدد شكل المنحنى: الدرجة 2 بتبقى parabola، الدرجة 3 منحنى تكعيبي، الدرجة 4 منحنى رباعي.
- كل ما الدرجة تعلى، المرونة تزيد والداتا المعقدة تتظبط أكتر، بس خطر الـ overfitting بيزيد.

## تحويلات nonlinear تانية

- اللوغاريتم: بيحوّل الداتا عشان خط مستقيم ينفع مع الداتا المتحولة.
- الأسّي (exponential): للداتا اللي بتزيد بسرعة متزايدة مع الوقت.
- الـ Sigmoid: منحنى على شكل حرف S، بيستخدم في نمو السكان وانتشار الأمراض.
- الـ Radial basis function: منحنى على شكل جرس، للداتا اللي ليها نمط محلي.

## الـ Overfitting

الـ overfitting لما الموديل يبقى معقد أوي ويحفظ داتا التدريب بالظبط، بالـ noise والتقلبات العشوائية اللي فيها. بيبقى كويس على داتا التدريب ووحش على داتا جديدة مشافهاش.

مثال الفيديو: الداتا ماشية على trend تربيعي. ركّبنا polynomial من الدرجة 1 و 2 و 3 و 10.

- الدرجة 1 underfit: مش قادرة تمسك الـ trend.
- الدرجة 2 مظبوطة.
- الدرجة 10 overfit: مسكت الـ noise.

التلات تركيبات من الفيديو على نفس الداتا: الدرجة 1 underfit، والدرجة 2 مظبوطة، والدرجة 10 overfit.

![](../Charts/chart-poly.png)

## رسمة

```mermaid
flowchart LR
    A[الدرجة 1: underfit] --> B[الدرجة 2: مظبوطة]
    B --> C[الدرجة 10: overfit]
```

## نكتشف الـ overfitting إزاي؟

- الـ Cross-validation: نقسم الداتا لـ training و validation. لو الموديل كويس على التدريب ووحش على الـ validation، غالباً فيه overfitting.
- الـ Learning curves: بنرسم الأداء مع حجم داتا التدريب. لو الـ training error أقل بكتير من الـ validation error، الموديل overfit.

## نتجنب الـ overfitting إزاي؟

- نستخدم موديلات أبسط.
- الـ Regularization (L1 و L2): بتعاقب قيم البارامترز الكبيرة عشان الموديل ميحفظش الـ noise.
- داتا تدريب أكتر.
- الـ Ensemble methods (زي random forests و gradient boosting): بندمج كذا موديل.
- الـ Early stopping: نوقف التدريب لما الأداء على الـ validation يبطل يتحسن.

> [!tip]- تلميح
> الـ polynomial regression nonlinear في الـ input اللي هو $x$ بس linear في البارامترز theta. دي الحيلة كلها: بناخد منحنيات واحنا لسه بنستخدم رياضيات الـ linear regression.

## جرّب بنفسك

1. الداتا ماشية على خط مستقيم. إيه اللي هيحصل لو ركّبت polynomial من الدرجة 10 عليها؟
2. الموديل بتاعك جاب 99% على داتا التدريب و 60% على الـ validation. إيه الغلط اللي غالباً حاصل؟

## لينكات

- اللي قبله: [[03 - Introduction to Multiple Linear Regression - عربي]]
- اللي بعده: [[05 - Introduction to Logistic Regression - عربي]]
