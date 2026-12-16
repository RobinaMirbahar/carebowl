# CareBowl: Low-Cost Micro-Fundraising for Hard-to-Adopt Pets on PetFinder.my

**Tracks:** Main Track, Budget Deployment Award, Community Engagement Award  
**License:** MIT (code), CC BY 4.0 (writeup)  
**Live App:** `[INSERT LIVE URL]`  
**GitHub Repo:** `[INSERT GITHUB URL]`  
**Demo Video (under 3 min):** `[INSERT YOUTUBE URL]`  
**Kaggle Notebook:** `carebowl-fundraising-ml.ipynb`

---

## 1. The Problem

Shelters and independent rescuers on PetFinder.my face a common funding bottleneck. Puppies and kittens usually get adopted quickly, while older pets, animals with medical issues, or listings with sparse descriptions stay in care much longer and drive most ongoing food and vet bills.

Meanwhile, many visitors cannot adopt right now, but will gladly chip in \$3 or \$5 to feed a specific animal. Generic "Donate" buttons rarely capture that intent because they feel disconnected from the pet on screen.

**CareBowl** is a lightweight web app and embeddable card widget built to close that gap. Two small ML models exported directly to the browser (pure JS + 881-byte JSON distilled weights) flag long-stay pets, match them with small care goals (such as 2 days of meals or a vaccine top-up), and block duplicate or spam listings. Inference runs at **\$0.00 cost**, with no GPUs, no paid LLM APIs, and no live scraping of PetFinder.my.

---

## 2. How the Money Works

### Who Pays
* **Individual supporters:** Visitors who want to help a specific animal fund a small care item (\$3 for 2 days of food, \$10 for basic meds/vaccines, or \$18/month as a recurring care buddy).
* **Local sponsors (optional):** Pet shops or clinics can fund matching pools for senior or medical-need pets in exchange for a small sponsor credit on the receipt card.

### Fund Routing
When a supporter picks a care goal (priced in Malaysian RM / USD), CareBowl runs a simulated checkout and webhook flow with a Malaysian payment rail selector (**DuitNow QR**, **FPX**, or **Touch 'n Go eWallet**) and logs the split in a public shelter ledger:
* **90%** goes to the verified shelter or rescuer for that pet's food and vet costs.
* **7%** goes to PetFinder.my for platform verification and upkeep.
* **~3%** covers payment processing fees.

After checkout, the supporter gets a downloadable Supporter Receipt Card to save or share on WhatsApp and social media. Based on animal-welfare fundraising benchmarks, converting even a small slice of one-time micro-donors into \$18/month sustainers beats an average \$61 one-time gift in under four months.

---

## 3. Data Science and Modeling

Both models are trained and validated end-to-end in `carebowl-fundraising-ml.ipynb`. Heavy deep-learning and LLM pipelines were avoided on purpose so the system stays cheap to host and simple to maintain.

### Model 1: Long-Stay Risk Model (LightGBM + Pure-JSON Browser Export)
* **Task:** Predict which pet profiles are likely to stay unadopted longer so CareBowl can prioritize them for fundraising.
* **Features:** Tabular fields (age, species, breed mix, health, vaccination/sterilization flags, fee, photo count) plus lightweight bio text features (length, word count, and regex medical/urgency keyword flags).
* **Validation:** **5-fold `StratifiedGroupKFold` grouped by `RescuerID`**, with all encoders and Platt calibrators fit strictly inside each fold to prevent rescuer leakage.
  * ROC-AUC: `0.7274` (`95% CI: [0.7183, 0.7360]`, `14,993` pets, `5,595` rescuers)
  * Macro-F1: `0.5672` (`0.5694` Platt-calibrated)
  * Brier Score (calibration): `0.1760` (`ECE: 0.0080` Platt-calibrated)
* **Fairness check:** Audited error rates across dogs vs. cats and solo rescuers vs. larger shelters so smaller rescuers are not penalized.

### Model 2: Micro-Ask Tier Selector
* **Task:** Pick the donation tier (`$3`, `$5`, `$10`, `$18/mo`, `$25`) that maximizes expected net funds raised for a given pet urgency level and visitor context (mobile vs. desktop, browsing depth):
  $$\text{Expected Net} = P(\text{donate} \mid \text{context}, \text{tier}) \times (\text{amount} - \text{fee})$$
* **Data and validation:** Trained on a synthetic donor-response dataset grounded in published nonprofit benchmarks (8% to 11% typical donation-page conversion, lower average ticket sizes on mobile, \$18/month sustainer average). Offline policy evaluation in the notebook compares this dynamic selector against a static \$10 ask and shows `+2.56%` (`95% CI: [+2.46%, +2.66%]`) higher expected net funds raised.

### Bot, Duplicate, and Abuse Protection
CareBowl uses a two-layer guard tested in the notebook and wired into the app:
1. **Browser-Side Canvas `dHash` Duplicate-Photo Check:** Using HTML5 Canvas, the app computes a 64-bit perceptual difference hash (`dHash`) locally in the browser and checks Hamming distances against existing listing photos to flag re-uploaded or stolen images before a campaign goes live.
2. **Listing Anomaly & Rate-Limit Rules:** Flags burst submissions, copied bios, and abnormal fee or urgency patterns for review.

### Rescuer Profile Tips
Using LightGBM gain and split feature importance from Model 1, the app also shows rescuers 2–3 plain-language suggestions (for example, adding vaccination details or an extra photo) that correlate with faster adoption.

---

## 4. How Judges Can Test It

Open the live URL to explore the faceted pet browse strip (**All Pets**, **Dogs**, **Cats**, **Urgent Care**), click **Apply to Adopt**, or open **`+ Custom Pet Profile`** to score an unseen pet:
1. The browser runs Model 1 locally in under 100 ms, showing long-stay risk, plain-language profile tips, and a collapsible **ML Model Telemetry** drawer with live 22-feature contribution bars and the expected-net EV tier curve.
2. Upload a pet photo or use the 1-click Duplicate Guard test to trigger the browser-side Canvas `dHash` check (Hamming distance <= 8) immediately.
3. Toggle the **Adoption Status Lifecycle** (**Available** / **Medical Care** / **Adopted**) to see the celebratory *"Found a Forever Home!"* state redirect supporters to the highest-need waiting pet.
4. Pick a Malaysian RM care tier via **DuitNow QR**, **FPX**, or **Touch 'n Go eWallet** to log the 90/7/3 split in the public ledger and download the PNG Supporter Receipt Card.

Everything runs on exported model files in the browser with no live calls to PetFinder.my.

---

## 5. Hosting Cost vs. Expected Funds Raised (per 1,000 Active Users)

### Estimated Monthly Cost
| Component | Setup | Est. Cost / 1,000 Users |
| :--- | :--- | :---: |
| Frontend | Static site (Cloudflare Pages / Vercel free tier) | \$0.00 |
| ML Inference | Client-side browser JS + JSON distilled model (zero server compute) | \$0.00 |
| Ledger Storage | Serverless Postgres / Firestore free tier | \$0.00 – \$0.25 |
| **Total** | **100% browser inference, no GPU or LLM APIs** | **\$0.00 – \$0.25 / month** |

### Expected Funds Raised (Conservative to Optimistic)
Assuming general browsing traffic (much lower conversion than a dedicated donation page):

| Scenario | Conversion | Avg. Gift | Gross Raised / 1k Users | Monthly Hosting Cost | Net Margin (Pre-Fee) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Conservative | 1.5% (15 donors) | \$5.00 | \$75.00 | \$0.25 | 99.7% |
| Base | 3.0% (30 donors) | \$8.00 | \$240.00 | \$0.25 | 99.9% |
| Optimistic | 5.0% (50 donors) | \$12.00 | \$600.00 | \$0.25 | 99.96% |

Even under conservative assumptions, expected funds raised exceed hosting and inference costs by roughly **300×**.

---

## 6. Limitations & Real-World Guardrails

Three practical constraints matter before deploying CareBowl to live traffic:

* **Synthetic donor-policy assumptions:** Model 2 is trained and evaluated offline on a synthetic donor-response simulator calibrated to published nonprofit benchmarks, not live PetFinder.my payment logs. Local Malaysian willingness to pay, FPX vs. card friction, and seasonal giving will differ from those priors. In production, CareBowl should start behind an A/B test (or bandit warm-up) against a fixed default ask until live conversion data replaces the synthetic policy.
* **Cold-start shelters and solo rescuers:** New rescuers have no adoption history and often post fewer photos or shorter bios. Grouping 5-fold CV by `RescuerID` prevents Model 1 from memorizing known shelters, and feature-importance-based tips help rescuers improve listings instead of penalizing sparse profiles. New accounts still need lightweight onboarding verification (phone check or partner-shelter vouching) before payouts are enabled.
* **Human-in-the-loop abuse review:** Browser-side Canvas `dHash` matching and rate-limit rules catch obvious photo reuse and spam bursts cheaply, but cannot verify vet invoices and can trigger false positives (such as a returned pet or two volunteers posting the same litter). Flagged campaigns should pause payouts and route to a human moderation queue rather than silently blocking legitimate rescuers.

---

## 7. Deployment and Open Source

All code is MIT-licensed and this writeup is CC BY 4.0. Because CareBowl only needs a standard JSON pet profile to score a listing, PetFinder.my can embed it directly on pet pages and wire the checkout hook to their existing Malaysian payment provider (FPX, Stripe, or Touch 'n Go eWallet) with minimal engineering work.
