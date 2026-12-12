# مقدمة عن الـ Simple Linear Regression

الكورس: Machine Learning with Python — الأسبوع 2: Linear and Logistic Regression
الفيديو 2 من 6 (5 دقايق) — النسخة الإنجليزي: [[02 - Introduction to Simple Linear Regression]]

## الفكرة باختصار

الـ simple linear regression بيرسم خط مستقيم يعدي في الداتا اللي فيها feature واحدة و target واحد. مثال: استهلاك البنزين بتاع عربية من حجم الموتور. الخط بيتحدد ببارامترين، وبندور على أحسن قيم ليهم عن طريق تقليل الـ error.

## الموديل

$$
\hat{y} = \theta_0 + \theta_1 x
$$

- $\hat{y}$ القيمة المتوقعة، و $x$ الـ feature (حجم الموتور).
- $\theta_1$ هو الـ slope (الـ coefficient): استهلاك البنزين بيزيد قد إيه لما حجم الموتور يزيد وحدة واحدة.
- $\theta_0$ هو الـ intercept (الـ bias): استهلاك البنزين المتوقع لما حجم الموتور يكون صفر.

الـ scatter plot من الفيديو: النقط هي الداتا الحقيقية، والخط هو الموديل.

![](../Charts/chart-scatter-line.png)

## بنلاقي theta0 و theta1 إزاي؟

إننا نلاقي أحسن خط دي مشكلة optimization. محتاجين objective function تقيس الخط كويس ولا لأ.

### الـ Mean Squared Error (MSE)

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

هو متوسط مربعات الفروق بين القيم الحقيقية والمتوقعة. لما $\theta_0$ و $\theta_1$ يبقوا في أحسن قيم ليهم، الـ MSE بيوصل لأقل قيمة.

منحنى الـ MSE من الفيديو: طبق واحد، و minimum واحد عند theta1 = 2.6.

![](../Charts/chart-mse-curve.png)

### الـ Gradient descent

- الـ MSE convex في $\theta_1$: ليها minimum واحد على مستوى العالم كله.
- بنبدأ بقيمة أولية لـ $\theta_1$ ونحسب الـ gradient بتاع الـ MSE عند النقطة دي.
- لو الـ gradient موجب، نقلل $\theta_1$. ولو سالب، نزود $\theta_1$.
- حجم الخطوة بيعتمد على الـ learning rate. لو صغير هنحتاج iterations كتير عشان نوصل. ولو كبير ممكن الـ gradient descent يبوظ (diverge).
- في مثال الفيديو: learning rate = 0.001، و $\theta_1$ بدأ من 0 ووصل لحوالي 2.6.

## رسمة

```mermaid
flowchart LR
    A[نبدأ بـ theta1] --> B[نحسب gradient الـ MSE]
    B --> C{إشارة الـ gradient؟}
    C -->|موجب| D[نقلل theta1]
    C -->|سالب| E[نزود theta1]
    D --> B
    E --> B
```

## داتا nonlinear بموديل linear

الـ simple linear regression ممكن يتعامل مع علاقات nonlinear عن طريق الـ polynomial features. لو استخدمنا مربع حجم الموتور كـ feature، العلاقة بين $x^2$ واستهلاك البنزين بتبقى خطية، وده هو هو تركيب منحنى تربيعي على الداتا الأصلية.

## تطبيقات

أسعار البيوت من المساحة، المبيعات من مصاريف الإعلانات، توقع الطلب، عوائد الأسهم مقابل السوق، نتائج المرضى من القياسات الطبية، سلوك العملاء في الماركتينج.

> [!tip]- تلميح
> الـ MSE مربّع عن قصد: الأخطاء الكبيرة بتتعاقب أكتر بكتير من الصغيرة، والتربيع بيخلي الدالة ناعمة فالـ gradient descent يعرف يشتغل عليها.

## جرّب بنفسك

1. لو $\theta_1 = 0$، الموديل هيتوقع إيه لكل $x$؟
2. ليه learning rate كبير أوي بيخلي الـ gradient descent يبوظ؟

## لينكات

- اللي قبله: [[01 - Introduction to Regression - عربي]]
- اللي بعده: [[03 - Introduction to Multiple Linear Regression - عربي]]
