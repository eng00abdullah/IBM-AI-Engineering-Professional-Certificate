# ملخص قوانين الأسبوع 2: Linear and Logistic Regression

## الـ Simple linear regression

$$
\hat{y} = \theta_0 + \theta_1 x
$$

- $\theta_1$: الـ slope / الـ coefficient. التغير في $\hat{y}$ لما $x$ يزيد وحدة واحدة.
- $\theta_0$: الـ intercept / الـ bias. التنبؤ لما $x = 0$.

## الـ Mean Squared Error

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

متوسط مربعات الأخطاء. بنقلله. Convex في $\theta_1$ وليه minimum واحد على مستوى العالم.

## الـ Gradient descent

$$
\theta_j := \theta_j - \alpha \frac{\partial J}{\partial \theta_j}
$$

- $\alpha$ هو الـ learning rate. صغير: وصول بطيء. كبير: ممكن يبوظ.
- الـ gradient موجب: نقلل theta. الـ gradient سالب: نزود theta.
- مثال الفيديوهات: learning rate 0.001، و $\theta_1$ بدأ من 0 ووصل لحوالي 2.6.

## الـ Multiple linear regression

$$
\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + ... + \theta_n x_n
$$

coefficient لكل feature، زائد bias واحد.

## الـ Polynomial regression

$$
\hat{y} = \theta_0 + \theta_1 x + \theta_2 x^2 + \theta_3 x^3 + ...
$$

- الدرجة 2: parabola. الدرجة 3: منحنى تكعيبي. الدرجة 4: منحنى رباعي.
- Nonlinear في $x$ و linear في البارامترز، فالـ linear regression لسه بيعرف يركّبها.
- كل ما الدرجة تعلى، المرونة تزيد وخطر الـ overfitting يزيد.

## الـ Overfitting

- الموديل بيحفظ الـ noise بتاع التدريب، كويس على التدريب ووحش على الداتا الجديدة.
- الدرجة 1 على داتا تربيعية: underfit. الدرجة 2: مظبوطة. الدرجة 10: overfit.
- نكتشفه: cross-validation، و learning curves (الـ training error أقل بكتير من الـ validation error).
- نتجنبه: موديلات أبسط، regularization (L1/L2)، داتا أكتر، ensembles، early stopping.

## الـ Logistic regression

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = \theta^T x
$$

- الناتج احتمال بين 0 و 1. و $\sigma(0) = 0.5$.
- الـ threshold 0.5: فوقه يبقى class 1، تحته يبقى class 0.
- الـ Decision boundary: الخط اللي بيفصل الفئتين.
- بيفترض إن الداتا linearly separable.

## الـ Log loss

$$
J(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]
$$

- بيكافئ التنبؤات الواثقة الصح وبيعاقب التنبؤات الواثقة الغلط.
- بنقلله عشان ندرب الموديل.

## الـ Gradient descent مقابل الـ SGD

- الـ GD: الـ gradient على الداتا كلها في كل خطوة. بطيء على الداتا الكبيرة.
- الـ SGD: الـ gradient على عينة عشوائية. أسرع، بيكبر مع الداتا، بيلف حوالين الـ minimum، وممكن يعدي الـ local minima.
- نحسّن الـ SGD: نقلل الـ learning rate مع الوقت، أو نكبر حجم العينة.

## لينكات

- [[01 - Introduction to Regression - عربي]]
- [[02 - Introduction to Simple Linear Regression - عربي]]
- [[03 - Introduction to Multiple Linear Regression - عربي]]
- [[04 - Polynomial and Non-Linear Regression - عربي]]
- [[05 - Introduction to Logistic Regression - عربي]]
- [[06 - Training a Logistic Regression Model - عربي]]
