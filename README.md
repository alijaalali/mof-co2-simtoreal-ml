# Sim-to-real generalization benchmark for MOF/COF CO2 uptake prediction

Scripts and data for benchmarking whether machine-learning models trained
on simulated grand canonical Monte Carlo (GCMC) CO2-adsorption data
generalize to real, experimentally measured CO2 uptake in metal-organic
frameworks.

## Data

- `data/simulated_hmof_co2_dataset.csv` -- 137,652 simulated hMOF
  structures with GCMC-derived CO2 uptake at 0.15 bar, pulled from the
  MOFX-DB API. Columns: material name/ID, parsed composition, CO2 uptake
  (mmol/g) and isotherm temperature, plus structural descriptors (largest
  cavity diameter, pore-limiting diameter, void fraction, surface area).
- `data/real_co2_dataset.csv` -- 43 real, experimentally measured
  materials from the NIST Isotherm Database (ISODB), each individually
  verified against a primary or well-established secondary source before
  use. Columns include the parsed composition, interpolated CO2 uptake at
  0.15 bar, isotherm temperature, and every DOI the ISODB record cites.
- `data/real_co2_dataset_primary_doi.csv` -- the single primary-source DOI
  actually used for each real material's reported value (a material may
  have several candidate source DOIs; this file resolves each one to the
  specific isotherm record actually used).
- `data/real_co2_dataset_features.csv` -- the real dataset with 132 Magpie
  composition descriptors added (computed with `matminer`).
- `data/crossref_metadata_primary_sources.json` -- Crossref-verified
  bibliographic metadata for every distinct primary-source DOI behind the
  real dataset.
- `data/trade_name_curation_worklist.json`,
  `data/isodb_real_co2_materials_classified.json` -- the full working
  record of how each real material's trade name was resolved to a
  verified chemical composition, including cases where the literature
  itself disagreed or a working assumption was corrected.
- `data/cross_database_benchmark_results.json` -- the core benchmark
  result: all 24 model families, in-distribution (5-fold CV on the
  simulated pool) and zero-shot (real materials) metrics and predictions.
- The remaining `data/*.json` files are the outputs of the diagnostic
  suite described below (one file per analysis).

Simulated-side composition and structural descriptors are parsed directly
from each MOFX-DB record; real-side compositions are the individually
verified formulas described above, never assumed from a trade name alone.

## Pipeline (run in this order)

1. `01_pull_isodb_co2_isotherms.py` -- pull real single-component CO2
   isotherms from the NIST ISODB API.
2. `02_classify_real_material_names.py` -- classify each real material's
   name (trade name, bare chemical formula, or unresolved).
3. `03_pull_mofxdb_simulated.py` -- pull simulated hMOF structures and
   GCMC CO2 data from the MOFX-DB API.
4. `04_build_curation_worklist.py` -- build the trade-name curation
   worklist for materials whose composition is not a bare formula.
5. `05_build_real_dataset.py` -- assemble the final real-material dataset
   from verified compositions and interpolated uptake values.
6. `06_build_simulated_dataset.py` -- assemble the final simulated-pool
   dataset.
7. `07_add_magpie_features.py` -- add Magpie composition descriptors to
   both datasets.
8. `10_model_zoo.py` -- defines all 24 benchmarked model families.
9. `11_cross_database_benchmark.py` -- the core benchmark: in-distribution
   5-fold CV and zero-shot evaluation for all 24 models.
10. `12_dataset_composition_table.py` -- dataset composition/provenance
    statistics (row counts, source concentration, Gini coefficients).
11. `13_robustness_checks.py` -- seed-stability check, representative
    model subset.
12. `14_shap_analysis.py` -- SHAP feature attribution.
13. `15_bias_variance_decomposition.py` -- bias/variance decomposition of
    zero-shot error.
14. `16_synthetic_noise_robustness.py` -- synthetic training-label-noise
    sensitivity.
15. `17_hyperparameter_sensitivity.py` -- model-capacity sensitivity
    sweep.
16. `18_feature_space_diagnostics.py` -- UMAP embedding, maximum mean
    discrepancy, and applicability-domain distance.
17. `19_ad_error_correlation.py` -- correlation between applicability-
    domain distance and real per-material error.
18. `20_learning_curve.py` -- zero-shot accuracy vs. simulated
    training-set size.
19. `21_extra_diagnostics.py` -- naive baseline, feature-correlation,
    cross-model feature-importance agreement, partial dependence.
20. `22_resolve_primary_doi.py`, `23_fetch_crossref_metadata.py` --
    resolve each real material's primary source DOI and fetch its
    Crossref metadata.
21. `24_feature_sensitivity_cone.py` -- permutation-importance feature-
    sensitivity analysis.
22. `25_build_main_figures.py` -- builds every main-text figure from the
    result files above.
23. `26_si_parity_and_metrics.py`, `29_si_parity_indistribution.py` --
    supporting-information parity-plot figures and the full per-model
    metric table.
24. `27_graphical_abstract_version1.py`,
    `28_graphical_abstract_version2.py` -- graphical abstract figures.
25. `30_williams_leverage.py` -- Williams (hat-matrix leverage)
    applicability-domain diagnostic.
26. `31_gp_calibration.py` -- Gaussian-process uncertainty-calibration
    (nominal-vs-empirical coverage) check.
27. `32_williams_figure.py` -- builds the Williams-leverage figure from
    script 30's output.
28. `33_posthoc_extended_analysis.py` -- post-hoc diagnostics computed
    directly from the core benchmark's saved predictions (no refit):
    leave-one-out affine recalibration, source-publication cluster-
    bootstrap confidence intervals, worst-residual and metal-node-
    subgroup bias breakdowns, cross-model rank correlation, a leave-one-
    source-publication-out jackknife, and split-conformal prediction-
    interval coverage.
29. `35_fewshot_calibration_curve.py` -- how affine-recalibration
    accuracy scales with the number of real materials used for
    calibration.
30. `36_extended_figures.py` -- builds the label-distribution-shift,
    few-shot calibration-curve, Taylor-diagram, and rank-correlation-
    heatmap figures from the result files above.
31. `37_calibration_coverage_figure.py` -- builds the nominal-vs-
    empirical uncertainty-coverage figure comparing GaussianProcess's
    native predictive std (script 31) against the split-conformal
    intervals computed in script 33.

`plot_common.py` holds shared plotting utilities (model labels, category
colors, figure-saving helper) used across the figure-building scripts.

## Requirements

Python 3.11, scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch,
matminer, pymatgen, SHAP, umap-learn, pandas, numpy, matplotlib.

## License

No license file is included; all rights reserved by the authors unless a
license is added in a future update.
