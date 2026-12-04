# Task 6 report

Student ID: 3132
Variant: 0 (3132 % 4 = 0)

## Part A — Who will leave?

Code: `kubantov_task6.ipynb`, section Part A (Random Forest, 500 trees, min_samples_leaf=20; city/plan/contract one-hot encoded).

1. Columns used, and every column left out with its reason: used city, plan, contract, age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d (all known at the snapshot date). Left out `customer_id` (an identifier, no behaviour in it) and `days_since_last_login`: it is counted to the export date, and train was exported 15 Sep, after the 90 days, so leavers have large values *because* they already left (mean 55 days vs 3.6 for stayers). Test was exported on the snapshot date, so there the column cannot know the future (its correlation with every other test column is ≈0). Using it, CV claims 0.956 — a fake number.
2. My estimate of precision at 10 %, and how I got it: **≈0.53** (mean 0.526, std 0.032, range 0.46–0.58) from 5-fold stratified CV repeated 3 times on churn_train: fit on 4/5, take the top 10 % scores of the held-out 1/5, count real leavers. It can be trusted because every fold is scored on customers the model never saw and the leaky column is excluded; base rate is 0.149, so the model is ≈3.5× better than random.
3. One limit of my model: it is trained on the June cohort and applied to September; if churn drivers change with the season (or a new tariff/competitor offer appears) the real precision can be lower than the CV estimate, which cannot check this time shift.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why: dropped `customer_id` and `account_number` (identifiers; the account number is 6 random unique digits, not behaviour). For the 40 faulty records (point 3) I replaced the charged spend by the spend their usage implies, so a billing error does not decide the customer type. Then I standardised all 5 columns (spend, data, voice, roaming, top-ups) to mean 0 / std 1, because spend is in thousands of tenge and roaming/top-ups are single digits — without scaling K-means distances would be driven almost only by spend and voice.
2. How I chose the number of groups, and one line per group: K-means for k = 2…8, silhouette was highest at **k = 4** (0.56; k=3: 0.45, k=5: 0.49). k = 5 and 6 only split an existing group by top-ups count, not a new usage pattern. Groups (mean values):
   - 0 — **data users** (698): ≈40 GB data, ≈155 voice min, spend ≈8,500 tg.
   - 1 — **voice users** (587): ≈900 voice min, ≈8 GB data, spend ≈8,300 tg.
   - 2 — **light / budget users** (316): ≈4 GB, ≈126 min, ≈1.7 top-ups, spend ≈3,000 tg.
   - 3 — **travellers** (399): ≈9 roaming days, ≈20 GB, ≈350 min, spend ≈8,500 tg.
3. How I decided which records are suspicious: spend is charged from usage, so I fitted a robust Huber regression spend ≈ 1486 + 150.7·GB + 6.0·min + 219·roaming days (Huber ignores the bad rows instead of bending towards them) and took the robust z-score of each residual. There is a clean gap: the 40th record has |z| = 9.5, the 41st only 4.2. These 40 are charged ≈0.4–0.7× (27 records) or ≈1.3–3.2× (13 records) what their own usage costs → `unusual.csv`.

## Part C — Support messages

Model: TF-IDF of words (sublinear tf) + logistic regression (C = 10), trained on the text **with the reference line `Ref KZ-xx, desk xx` removed**.

1. My estimate of macro-F1, and how I got it: **≈0.82** (mean 0.824, std 0.014, range 0.80–0.85) from 5-fold stratified CV repeated 3 times on messages_train, with the reference line removed in every fold. Per topic (out-of-fold): network 0.85, billing 0.84, account 0.84, device 0.77 — device is the hardest. Bigrams, linear SVM and Naive Bayes all gave 0.815–0.83. Many tickets also contain filler sentences ("Please help.", "It does not work.") or a sentence from another topic, which limits the score.
2. The words my model relies on most for each topic, and what that told me: when I first kept the reference line, the top word of every topic was the desk code (billing **m2**, account **r7**, device **k4**, network **t9**) and CV showed a fake 0.98. In closed tickets the desk matches the topic 98.4 % of the time because it is set after an operator read the ticket, but on the new tickets it agrees with the text only 22.9 % (chance ≈ 25 %), so it is useless there and I removed it. Without it the top words describe the real problem — billing: *payment, price, refund, fee, failed*; network: *connection, unstable, down, website, mobile*; device: *router, sim, modem, damaged, hotspot, tablet*; account: *profile, number, delete, personal, registered, verification, app*.
