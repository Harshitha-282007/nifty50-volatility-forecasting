_Written by hand from the tables above (out-of-sample origins 2019-01-01 to 2026-12-04, monthly re-estimation, proxy = mean r2). If the tables change, this section must be rewritten; it is not generated._

### Which models perform best, and how confident are we?

| h | lowest QLIKE | what the evidence supports |
|---|---|---|
| 1 | COMB (1.4449; ratio to GARCH 0.973) | COMB is significantly better than GARCH (HLN-DM -3.94, p < 0.001, and -3.4 on non-overlapping origins). But COMB, VIX-only and GJR-t form the 90% MCS together (p = 0.731, 0.731, 0.731): the data cannot rank those three. GARCH, EWMA, HV20 and HAR-RV (MCS p = 0.024 each) and HAR-VIX (p = 0.002) are eliminated. |
| 5 | VIX-only (0.3755; ratio 0.859) | VIX-only beats GARCH with HLN-DM -1.97 (p = 0.049, not significant on the 393 non-overlapping origins: p = 0.054). COMB (p = 0.009) and GJR-t (p = 0.083, but p = 0.014 non-overlapping) are close behind. MCS = {VIX-only, COMB, GJR-t}; GARCH is out (p = 0.093). |
| 22 | GJR-t (0.3178; ratio 0.857) | No model is significantly better than GARCH (smallest p among the models with lower loss: 0.159). The MCS contains all 8 models (p = 0.251): at h = 22 the data cannot separate any of them. Only EWMA is significantly worse than GARCH (p = 0.032). |

Squared error (the secondary loss) never separates a challenger from GARCH at any horizon (smallest DM p = 0.088, COMB at h = 5), and the MSE MCS keeps 7 to 8 of 8 models. Every ranking that is "significant" is a QLIKE ranking, and several are borderline (p of 0.049 and 0.053).

### A. Do range-HAR and VIX-based models beat GARCH, EWMA and HV20?

* **Range-HAR cannot be assessed.** The Week 4 forecast table has no range-based HAR models; none was added.
* **VIX-only beats all three baselines on QLIKE and MSE at h = 1 and 5** (QLIKE ratios 0.977 / 0.964 / 0.956 at h = 1 and 0.859 / 0.804 / 0.781 at h = 5 against GARCH / EWMA / HV20). Against GARCH the QLIKE difference is borderline (p = 0.053 at h = 1, 0.049 at h = 5) and the MSE difference is not significant (p = 0.123, 0.095). It is in the MCS at both horizons. Against EWMA and HV20 no separate test was run; both are significantly worse than GARCH on QLIKE at h = 1 (p = 0.029, 0.020), HV20 at h = 5 (p = 0.021), so the ordering is consistent, not independently tested.
* **At h = 22 there is no QLIKE gain from VIX** (VIX-only ratio 1.008, HAR-VIX 0.972, DM p = 0.953 and 0.715). VIX-only has the lowest MSE (ratio 0.844) but the difference is not significant (p = 0.231).
* **HAR-VIX in levels is not a good model here.** Its QLIKE is the worst of the eight at h = 1 (ratio to GARCH 1.425, mean 2.116 against 1.485) and h = 5 (ratio 2.047), because the HAR floor replaces its forecast on 28% (h = 1) and 14% (h = 5) of origins. Its MSE is not bad (ratio 1.009, 0.941, 0.856). The VIX models that work are the ones with no regression to extrapolate (VIX-only, and COMB, which averages it in).
* **The best non-VIX model, GJR-t, is as good as the VIX models.** It is in every MCS, is first at h = 22, and at h = 1 and 5 the MCS cannot separate it from VIX-only. So VIX is not needed to beat GARCH, EWMA and HV20 in this sample; asymmetric errors do about as well.

### B. Is VIX's value horizon-dependent? Does it increase at longer horizons?

| h | VIX-only / GARCH QLIKE | VIX-only / GARCH MSE | HAR-VIX / HAR-RV MSE | Clark-West t | encompassing t(b3) | VIX-only calibration (slope b, joint p) |
|---|---|---|---|---|---|---|
| 1 | 0.977 | 0.966 | 0.970 | 1.82 | 2.20 | 1.94, p = 0.147 |
| 5 | 0.859 | 0.874 | 0.908 | 2.04 | 2.94 | 1.76, p = 0.193 |
| 22 | 1.008 | 0.844 | 0.938 | 1.73 | 3.65 | 0.91, p = 0.277 |

* **Horizon-dependent: yes, in the sense that the size of VIX's benefit differs by horizon. Increasing with horizon: not as a general statement.** On QLIKE (headline) VIX-only's advantage over GARCH peaks at h = 5 and is gone at h = 22. The gain from adding VIX to HAR (MSE ratio, Clark-West t) also peaks at h = 5 (0.908, t = 2.04), not at 22.
* **Two measures do increase with horizon:** the conditional t-statistic on VIX in the encompassing regression (2.20, 2.94, 3.65), and calibration, where only VIX-based forecasts pass the Mincer-Zarnowitz test at h = 22 (VIX-only b = 0.91, HAR-VIX 0.94) while GARCH (b = 0.54), GJR-t (0.52), EWMA (0.41) and HV20 (0.32) are rejected (joint p < 0.001) with slopes well below 1. VIX-only also has the lowest MSE at h = 22. None of these differences in MSE is statistically significant.
* This does not confirm the prediction that VIX is "significantly better at long horizons" in forecast loss; it is supported only by the information and calibration measures.

### C. Does VIX survive alongside HAR and GARCH?

* **Yes, at every horizon.** The VIX coefficient in `RV = a + b1 h_GARCH + b2 h_HAR + b3 h_VIX` is 3.03 (SE 1.38, p = 0.028, 95% CI 0.33 to 5.72) at h = 1, 2.94 (SE 1.00, p = 0.003, CI 0.98 to 4.91) at h = 5 and 1.24 (SE 0.34, p < 0.001, CI 0.58 to 1.91) at h = 22. R2 is 0.22, 0.47, 0.20.
* The nested out-of-sample test agrees: Clark-West (HAR-VIX against HAR-RV, squared error, one-sided) rejects equal MSPE at all three horizons (t = 1.82, 2.04, 1.73; p = 0.034, 0.021, 0.042), with MSPE ratios of 0.970, 0.908, 0.938.
* **GARCH and HAR add little once VIX is in.** At h = 1 neither is significant (p = 0.585, 0.745); at h = 5 neither (p = 0.070, 0.807). At h = 22 both are significant but with opposite signs (GARCH -0.77, HAR +0.73).
* **Read the GARCH and HAR coefficients with caution.** The two forecasts are correlated at 0.958, 0.870 and 0.971 and their variance inflation factors reach 26.5 (GARCH, h = 1) and 22.3 (h = 22). Opposite-signed coefficients on two near-duplicate forecasts are a collinearity pattern, not a finding that GARCH hurts. The VIX coefficient is the most reliably estimated (VIF 4.9 to 6.5).
* The h = 1 result is the weakest: p = 0.028 would not survive a Bonferroni correction across the three horizons (threshold 0.017), whereas the results at h = 5 and 22 would. The 95% interval at h = 1 is wide (0.33 to 5.72).
* The coefficients are not comparable to 1: h_VIX is a constant times the implied variance, so b3 depends on that constant and on the scale of the other two forecasts. The test is about whether b3 differs from zero.

### Caveats that apply to everything above

* The proxy is a squared return: noisy, so power is low. "Not rejected" (calibration, MCS membership, non-significant DM) is mostly lack of power, not evidence of equality. The MZ confidence intervals for b at h = 1 and 5 are wide (for example GARCH at h = 1: 0.36 to 1.59).
* Overlapping targets: the effective sample is much smaller than 1,944 to 1,964 at h = 22 (89 non-overlapping origins). Longer-horizon results lean on HAC corrections.
* The HLN correction was derived for a rectangular kernel with lag h - 1; the longer Bartlett bandwidth follows the frozen plan, so the correction is approximate.
* This out-of-sample period was already examined in EXP-05 and EXP-06, so these results are exploratory in the sense of PLAN-01, not a clean single look. The HAR-VIX floor problem was found before this analysis and the model was left unchanged.
* A different picture from EXP-06 (where HAR-VIX models ranked in the top four at every horizon) comes from the design change: fixed 2010-2018 parameters then, monthly expanding re-estimation including the 2020 crash now.
* Statistical significance is not economic significance. A 2 to 3% lower QLIKE says the ranking is probably not a sampling accident; it does not say that the difference matters for risk or trading. That is a Week 6 question.
* 21 DM comparisons per loss are reported without multiplicity correction; borderline p-values (0.049 to 0.055) should be treated as inconclusive.
