# Publishing to GitHub

Do these steps on your own computer.

1. Create an **empty** repository on GitHub named `fraud-detection-mlops`
   (no README, no license, no .gitignore, because the project has them).
2. In a terminal, inside the project folder:

```bash
git init -b main                      # skip if .git already exists
git add .
git status                            # check: no data/*.csv, no mlflow.db, no models/*.joblib
git commit -m "Fraud detection system with MLflow, FastAPI, Docker and CI"
git remote add origin https://github.com/ArslonbekArapov/fraud-detection-mlops.git
git push -u origin main
```

3. Open the **Actions** tab on GitHub and check that the CI workflow is green.
4. On the repository page, click the gear next to **About** and add a short
   description and topics: `machine-learning`, `fraud-detection`, `xgboost`,
   `mlflow`, `fastapi`, `docker`, `mlops`, `imbalanced-learning`.
5. Pin the repository on your GitHub profile.

Never commit `.env` files, API keys or passwords. This project needs none.
