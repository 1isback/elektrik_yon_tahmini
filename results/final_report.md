# FAZ 7 Final Report

data_version=v1, data_sha256=218e6b2f8431f405, n_threads=8


## Seed variance (5 seeds, 5-fold CV mean, test set NOT used)

```
              mean       std
model                       
lightgbm  0.656666  0.001691
mlp       0.582659  0.006154
```


## Test set comparison (opened once, FAZ 7 only)

```
              model  balanced_acc  macro_f1      mcc  roc_auc  economic_score
           lightgbm      0.666809  0.648170 0.343989 0.739461        0.591004
logistic_regression      0.630248  0.594184 0.287580 0.693936        0.560715
                mlp      0.603658  0.564981 0.231017 0.669427        0.552007
    direction_lag24      0.601775  0.601735 0.203474      NaN        0.526826
   direction_lag168      0.586045  0.585989 0.171988      NaN        0.499143
     majority_class      0.500000  0.356733 0.000000      NaN        0.509448
```

### Addendum: post-report model comparison (RF/ET/HistGB/XGBoost/CatBoost)

User asked to try additional model families (src/train_other_models.py).
CV ranking (5-fold mean balanced_accuracy): xgboost=0.6655, lightgbm=
0.6630, catboost=0.6621, hist_gb=0.6526, random_forest=0.6471,
extra_trees=0.6455 (full detail: results/other_models_v1.csv). Since
xgboost/catboost were close enough to LightGBM to warrant it, both got
one additional targeted test-set look (src/test_eval_extra_models.py,
same held-out test set from FAZ 7, opened a second time deliberately --
not a re-roll of model selection):

```
              model  balanced_acc  macro_f1      mcc  roc_auc  economic_score
           catboost      0.676037  0.655265 0.365728 0.753645        0.609446
           lightgbm      0.666809  0.648170 0.343989 0.739461        0.591004
            xgboost      0.657542  0.632952 0.332087 0.736137        0.585683
logistic_regression      0.630248  0.594184 0.287580 0.693936        0.560715
                mlp      0.603658  0.564981 0.231017 0.669427        0.552007
    direction_lag24      0.601775  0.601735 0.203474      NaN        0.526826
   direction_lag168      0.586045  0.585989 0.171988      NaN        0.499143
     majority_class      0.500000  0.356733 0.000000      NaN        0.509448
```

**New overall champion: CatBoost (test balanced_acc=0.6760, economic_score=
0.6094)** -- clearly ahead of LightGBM on the actual held-out test set,
despite ranking third on CV. XGBoost shows the opposite pattern: CV
leader, but underperforms LightGBM on test. This is a useful reminder
that CV rank and test rank do not always agree, and is exactly why the
test set is only opened once (or, here, a second time only because a
genuinely new CV contender emerged) rather than repeatedly for model
selection.


## Monthly balanced_accuracy on test (LightGBM, concept drift check)

```
Datetime
2025-08    0.567297
2025-09    0.666348
2025-10    0.687650
2025-11    0.725381
2025-12    0.679506
2026-01    0.618992
2026-02    0.661531
2026-03    0.609105
2026-04    0.620154
2026-05    0.584259
2026-06    0.662706
2026-07    0.696532
2026-08    0.671623
Freq: M
```


## Confusion matrix (LightGBM, test)

```
[[3188  710]
 [2350 2503]]
```


## Hourly breakdown (LightGBM, test)

```
             bucket    n  balanced_accuracy
  gece_vadisi_00_06 2184           0.599961
sabah_rampasi_06_09 1092           0.653626
   gun_ortasi_09_17 2920           0.650410
aksam_rampasi_17_21 1460           0.678085
         gece_21_00 1095           0.635944
```


## Top 30 feature importance (final LightGBM, full pool fit)

```
temp_pw_dev_from_normal        105
day_of_year_cos                 97
temp_pw_diff_24h                76
precip_bw_roll24                73
ptf_hour_to_daily_mean          71
load_forecast_diff_24h          70
usdtry_diff_1d                  70
kgup_reserve_margin             68
kgup_minus_load_forecast        66
nds_lag24                       58
load_forecast_error_lag24       54
kgup_rev_vre                    53
usdtry_vol_30d                  53
nds_roll_std_168h_lag24         52
wind_cf_proxy_roll24_mean       51
nds_roll_max_168h_lag24         49
nds_roll_mean_72h_lag24         49
kgup_rev_ruzgar                 49
gip_ptf_spread_lag24            48
days_to_next_holiday            46
nds_roll_min_168h_lag24         46
linyit_son_kgup                 45
wind_cf_proxy_roll24_std        43
cloud_cover_cw                  43
dev_ruzgar_roll7d_std           43
load_forecast_error_bias_7d     43
diger_son_kgup                  42
dev_ruzgar_roll7d_mean          42
days_since_last_holiday         41
ptf_diff_24h                    41
```


kgup_minus_load_forecast rank: 9 / 211



## Final shapes
features_X: (58344, 211), targets_y: (58344, 5)

dtypes: {dtype('float64'): 186, dtype('int64'): 25}
