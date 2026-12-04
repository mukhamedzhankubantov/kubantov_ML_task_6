# Task 6 report

Student ID: 3132
Variant: 0 (3132 % 4 = 0)

## Part A — Who will leave?

Code: `kubantov_task6.ipynb`, section Part A (Random Forest, 500 trees, min_samples_leaf=20; city/plan/contract one-hot encoded).

1. Columns used, and every column left out with its reason: used city, plan, contract, age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d (all known at the snapshot date). Left out `customer_id` (an identifier, no behaviour in it) and `days_since_last_login`: it is counted to the export date, and train was exported 15 Sep, after the 90 days, so leavers have large values *because* they already left (mean 55 days vs 3.6 for stayers). Test was exported on the snapshot date, so there the column cannot know the future (its correlation with every other test column is ≈0). Using it, CV claims 0.956 — a fake number.
2. My estimate of precision at 10 %, and how I got it: **≈0.53** (mean 0.526, std 0.032, range 0.46–0.58) from 5-fold stratified CV repeated 3 times on churn_train: fit on 4/5, take the top 10 % scores of the held-out 1/5, count real leavers. It can be trusted because every fold is scored on customers the model never saw and the leaky column is excluded; base rate is 0.149, so the model is ≈3.5× better than random.
3. One limit of my model: it is trained on the June cohort and applied to September; if churn drivers change with the season (or a new tariff/competitor offer appears) the real precision can be lower than the CV estimate, which cannot check this time shift.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why:
2. How I chose the number of groups, and one line per group:
3. How I decided which records are suspicious:

## Part C — Support messages

1. My estimate of macro-F1, and how I got it:
2. The words my model relies on most for each topic, and what that told me:
