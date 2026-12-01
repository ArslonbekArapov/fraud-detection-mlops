# Interview Questions and Practice Exercises

Practise answering out loud in 1 to 2 minutes each. Short model answers are
given; try to answer first, then read them.

## A. About this project ("walk me through it")

**1. Describe this project in 60 seconds.**
> I built an end-to-end fraud detection system on 285k real card
> transactions where only 0.17% are fraud. I compared five models with
> different imbalance strategies, tracked them in MLflow, and picked XGBoost
> by validation PR-AUC. On a held-out, time-based test set it reaches 0.79
> PR-AUC, 88% precision and 72% recall. It is served by a FastAPI service in
> Docker with about 10 ms median latency, and every push runs lint, 34 tests
> and a container smoke test in GitHub Actions.

**2. Why did you split by time and not randomly?**
> Production models predict the future from the past. A random split lets
> the model learn from transactions that happen after the ones it is tested
> on, which is leakage and inflates scores.

**3. Why PR-AUC instead of accuracy or ROC-AUC?**
> Accuracy is 99.8% for a model that never predicts fraud. ROC-AUC uses the
> false positive rate, whose denominator is the huge number of legitimate
> transactions, so it stays high even with many false alarms. PR-AUC focuses
> on the positive class.

**4. How did you pick the decision threshold?**
> On the validation set, I chose the threshold that maximises F1 (0.62) and
> stored it with the model. In a real deployment I would use a cost-based
> threshold agreed with the business.

**5. SMOTE made the logistic regression worse. Why might that be?**
> SMOTE interpolates between fraud points, which can create unrealistic
> samples in overlapping regions and shift the decision boundary toward more
> false positives. Class weights achieve a similar effect without inventing
> data. The lesson is to measure rather than assume.

**6. Your top three models differ by 0.01 PR-AUC. Is XGBoost really better?**
> Not convincingly. There are only 57 frauds in validation. I would use
> bootstrap confidence intervals or time-series cross-validation to compare
> them properly. I picked XGBoost because it was best and also 17x faster to
> train than random forest.

**7. Recall by count is 72% but by amount only 52%. What would you do?**
> Some missed frauds are large. I would use a cost-sensitive threshold, add
> amount-weighted training (sample weights), or add a rule that sends large
> uncertain transactions to manual review.

**8. How do you avoid training/serving skew?**
> Feature engineering is a scikit-learn transformer inside the pipeline, so
> the saved artifact includes it and the API calls the same code.

**9. What happens if the model file is missing when the API starts?**
> The app still starts, `/health` reports `degraded`, and prediction
> endpoints return 503, so orchestrators can detect it and the error is clear.

**10. Why pin library versions?**
> Pickled scikit-learn and XGBoost models can fail to load, or behave
> differently, with other library versions.

## B. Machine learning fundamentals

11. Explain precision, recall and F1. When would you prefer high recall?
12. What is the difference between bagging (random forest) and boosting (XGBoost)?
13. What does `scale_pos_weight` do in XGBoost? Why did we use the square root of the ratio?
14. Explain overfitting. Which XGBoost parameters control it? (`max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `learning_rate` with `n_estimators`)
15. What is PCA, and why did the dataset authors apply it?
16. Why must SMOTE only be applied to training data?
17. What is probability calibration and why might a fraud team need it?
18. What is data drift vs concept drift? Give a fraud example of each.

## C. MLOps and engineering

19. What does MLflow track, and what is the model registry for?
20. How would you roll out a new model version safely? (shadow mode, canary, A/B test, rollback)
21. What would you monitor after deployment? (latency, error rate, input drift, score distribution, delayed labels for precision/recall)
22. Why does the Dockerfile copy `requirements.txt` before the source code?
23. Why run the container as a non-root user?
24. Fraud labels often arrive weeks later (chargebacks). How does that affect monitoring and retraining?
25. How would you scale this API to 1,000 requests per second?

## D. Practical exercises (do them in this repo)

1. **Cost-based threshold.** Add a function to `evaluate.py` that picks the
   threshold minimising `FN_amount + 5 * FP` on validation. Compare the test
   results with the F1 threshold. *(30-60 min)*
2. **Confidence intervals.** Bootstrap the test set 1,000 times and report a
   95% interval for PR-AUC of each model. Are the top three really different?
   *(45 min)*
3. **Hyper-parameter search.** Use Optuna to tune XGBoost on validation
   PR-AUC (50 trials). Log each trial as a nested MLflow run. *(1-2 h)*
4. **Explainability.** Add SHAP values and return the top 3 reasons in the
   `/predict` response. Write a test for it. *(1-2 h)*
5. **New endpoint.** Add `GET /metrics` that returns the number of requests
   and the share of transactions flagged as fraud since start-up. *(30 min)*
6. **Deploy.** Deploy the Docker image to a free tier service and put the
   live URL in the README. *(1-2 h)*
