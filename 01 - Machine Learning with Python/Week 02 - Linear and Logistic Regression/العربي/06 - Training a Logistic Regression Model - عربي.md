# تدريب موديل الـ Logistic Regression

الكورس: Machine Learning with Python — الأسبوع 2: Linear and Logistic Regression
الفيديو 6 من 6 (6 دقايق) — النسخة الإنجليزي: [[06 - Training a Logistic Regression Model]]

## الفكرة باختصار

التدريب معناه إننا نلاقي البارامترز theta اللي تخلي الموديل يتنبأ بالفئات بأقل غلط. بنقيس الغلط بـ cost function اسمها log loss، وبنقللها بالـ gradient descent.

## خطوات التدريب

1. بنبدأ بمجموعة أولية من البارامترز theta (ممكن عشوائية).
2. بنتنبأ باحتمال إن الـ class تبقى 1 لكل observation.
3. بنقيس الغلط بين الفئات المتوقعة والحقيقية. ده هو الـ cost function.
4. بندور على theta جديدة تقلل الغلط.
5. بنكرر لحد ما الـ log loss يبقى صغير كفاية أو نوصل لعدد iterations معين.

## الـ Log loss

الـ log loss بتقيس قد إيه الاحتمالات المتوقعة مطابقة للفئات الحقيقية.

$$
J(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]
$$

- $y_i$ هي الـ class الحقيقية (0 أو 1)، و $\hat{p}_i$ هو الاحتمال المتوقع لـ class 1.
- إشارة السالب موجودة لأن لوغاريتم رقم بين 0 و 1 سالب.
- الـ log loss بيكافئ التنبؤات الواثقة الصح وبيعاقب التنبؤات الواثقة الغلط. لو الموديل قال 0.99 لـ class 1 والـ class الحقيقية 1، الـ loss صغير أوي. ولو قال 0.99 والـ class الحقيقية 0، الـ loss كبير أوي.
- بنوقف التدريب لما الـ log loss يبقى مرضي.

## الـ Gradient descent

الـ gradient descent بيعدّل theta خطوة بخطوة في اتجاه أسرع نزول للـ log loss، باستخدام المشتقة بتاعتها. الـ learning rate بيتحكم في حجم كل خطوة.

- الـ gradient بتاع سطح الـ log loss بيشاور لفوق، فالسالب بتاعه بيشاور لتحت.
- كل ما الميل يبقى أشد، الخطوة بتبقى أكبر. ولما نقرب من أقل نقطة، الميل بيقرب من الصفر.

## الـ Stochastic gradient descent (SGD)

الـ gradient descent العادي بيحسب الـ gradient على الداتا كلها في كل iteration، وده بطيء للداتا الكبيرة. الـ SGD بيقرّب الـ gradient باستخدام عينة عشوائية من الداتا.

- أسرع وبيكبر مع الداتا الكبيرة.
- أقل دقة في كل خطوة، وبيفضل يلف حوالين الـ minimum شوية.
- عنده فرصة أكبر إنه يعدي على الـ local minima ويلاقي الـ global minimum.
- ممكن نحسن الـ convergence بإننا نقلل الـ learning rate واحنا بنقرب، أو نكبر حجم العينة العشوائية بالتدريج.

منحنيات الـ log loss من الفيديو: لما الموديل يبقى واثق وغلط، الـ loss بيطير لفوق.

![](../Charts/chart-logloss.png)

## رسمة

```mermaid
flowchart LR
    A[نبدأ بـ theta] --> B[نتنبأ بالاحتمالات]
    B --> C[نحسب الـ log loss]
    C --> D[خطوة gradient descent]
    D --> E{الـ loss صغير كفاية؟}
    E -->|لأ| B
    E -->|آه| F[موديل متدرب]
```

> [!tip]- تلميح
> لو الـ loss بيزيد بدل ما يقل، غالباً الـ learning rate كبير أوي. ولو بيقل ببطء شديد، غالباً الـ learning rate صغير أوي.

## جرّب بنفسك

1. الموديل تنبأ بـ 0.9 لـ observation الـ class الحقيقية بتاعتها 0. الـ log loss بتاع الـ observation دي صغير ولا كبير؟ ليه؟
2. ليه الـ SGD أسرع من الـ gradient descent العادي على داتا كبيرة؟

## لينكات

- اللي قبله: [[05 - Introduction to Logistic Regression - عربي]]
- اللي بعده: [[Cheat Sheet - Week 02 - عربي]]
