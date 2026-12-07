# Team lead: GitHub submission

Repository: https://github.com/ibadabsar/TradeGuard-Customs-Anomaly-Detection

## If the repository is empty
Open PowerShell in the extracted TradeGuard folder (where README.md is located).

```powershell
git init
git add .
git commit -m "Submit TradeGuard customs anomaly detection project"
git branch -M main
git remote add origin https://github.com/ibadabsar/TradeGuard-Customs-Anomaly-Detection.git
git push -u origin main
```

## If the repository already contains commits
Clone it into a separate folder, copy the contents of this project into the clone (preserve its `.git` directory), review changes, then commit and push. Do not force push.

```powershell
git clone https://github.com/ibadabsar/TradeGuard-Customs-Anomaly-Detection.git
cd TradeGuard-Customs-Anomaly-Detection
# Copy the extracted project contents here before continuing.
git status
git add .
git commit -m "Update final TradeGuard project"
git push
```

GitHub authentication and write access are required. Verify README rendering, dataset, notebooks, source, results and references on GitHub. Submit the three individual documents separately with the repository URL.
