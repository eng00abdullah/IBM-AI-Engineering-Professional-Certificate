# مقدمة عن الـ Regression

الكورس: Machine Learning with Python — الأسبوع 2: Linear and Logistic Regression
الفيديو 1 من 6 (4 دقايق) — النسخة الإنجليزي: [[01 - Introduction to Regression]]

## الفكرة باختصار

الـ regression موديل supervised learning بيتنبأ برقم مستمر. بتدي له خصائص (features) بتاعة حاجة، وهو يتنبأ بقيمة ليها. مثال الفيديو: من حجم الموتور وعدد السلندرات واستهلاك البنزين بتاع عربية، نتنبأ بانبعاثات الـ CO2 بتاعتها.

## أهم النقط

- الحاجة اللي بنتنبأ بيها اسمها dependent variable (الـ target). والحاجات اللي بنتنبأ بيها اسمها independent variables (الـ features).
- Simple regression: متغير مستقل واحد بيتنبأ بالمتغير التابع.
- Multiple regression: أكتر من متغير مستقل.
- كل نوع منهم ممكن يكون linear (علاقة خط مستقيم) أو nonlinear.
- بنختار النوع حسب الداتا بتاعتنا وأنهي موديل بيعمل أحسن fit.

## بنستخدم الـ regression إمتى؟

لما الإجابة اللي عاوزينها تكون رقم مستمر:

- توقع مبيعات بياع في السنة من العملاء والـ leads والطلبات.
- سعر بيت من مساحته وعدد الأوض ومكانه.
- التنبؤ إمتى ماكينة هتحتاج صيانة بدل ما نستنى لحد ما تبوظ.
- الدخل من ساعات الشغل والتعليم والوظيفة والخبرة.
- كمية المطر من الحرارة والرطوبة وسرعة الرياح والضغط.
- احتمال وشدة حرائق الغابات، انتشار الأمراض المعدية، خطر الإصابة بالسكر أو أمراض القلب.

## خوارزميات الـ regression

- كلاسيكية: linear regression, polynomial regression.
- حديثة: random forest, XGBoost, k-nearest neighbors, support vector machines, neural networks.

## رسمة

```mermaid
flowchart LR
    A[Features: حجم الموتور، السلندرات، استهلاك البنزين] --> B[Regression model]
    B --> C[الـ CO2 المتوقعة]
```

> [!tip]- تلميح
> لو الإجابة رقم (سعر، حرارة، انبعاثات) فكر regression. لو الإجابة فئة (آه/لأ، سبام/مش سبام) فكر classification.

## جرّب بنفسك

1. التنبؤ بحرارة بكرة ده regression ولا classification؟ ليه؟
2. هات مثال على simple regression ومثال على multiple regression من حياتك اليومية.

## لينكات

- اللي بعده: [[02 - Introduction to Simple Linear Regression - عربي]]
