# Key Insights

## Customer Churn

- The churn rate is **55.41%**. Customers churn after an average subscription age of **2.23 months**. See [`Mean-Subscription-age.png`](../plots/Mean-Subscription-age.png) for details.
- Retention efforts should prioritize newer customers. The data suggests that customers with longer subscriptions are more likely to remain.

## Service Failures and Download Limits

- A chi-squared contingency test found evidence of an association between service failures and churn (**p = 0.02696**). The null hypothesis—that churn rates are the same for customers with and without service failures—was rejected.
- Download limits may also contribute to churn. Among the features tested, they showed the strongest potential influence. This result should be interpreted cautiously, as the available evidence does not establish a causal relationship.