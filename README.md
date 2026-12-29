<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/sinterra_logo_dark.svg">
  <img src="docs/graphics/sinterra_logo_light.svg" width="620" alt="Sinterra — ML inverse design of ceramic tile bodies">
</picture>

<a href="https://github.com/Ashfakur1/Sinterra">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=17&pause=1200&color=FE428E&center=true&vCenter=true&width=720&height=45&lines=Composition+%E2%86%92+properties%3F+Solved.;Properties+%E2%86%92+composition%3F+That%27s+the+inverse+problem.;48+lab+batches+%E2%9C%A6+200+synthetic+compositions;3+strategies+%E2%9C%A6+18+recipes+fabricated+%26+tested" alt="typing"/>
</a>

[![DOI](https://img.shields.io/badge/DOI-10.1007%2Fs40192--026--00484--z-0066CC?style=flat-square)](https://doi.org/10.1007/s40192-026-00484-z)
[![Journal](https://img.shields.io/badge/Integrating%20Materials%20and%20Manufacturing%20Innovation-Springer-00A86B?style=flat-square)](https://doi.org/10.1007/s40192-026-00484-z)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![Live Demo](https://img.shields.io/badge/🌐%20Live%20Demo-Streamlit%20App-FF4B4B?style=flat-square)](https://sinterra-hmgqikvnckt37bwq5whoby.streamlit.app/)
[![Video Walkthrough](https://img.shields.io/badge/▶%20Video%20Walkthrough-YouTube-EA4335?style=flat-square&logo=youtube&logoColor=white)](https://youtu.be/-uvzP7K77EI)

## 🚀 Live demo

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/app_mockup_dark.svg">
  <img src="docs/graphics/app_mockup_light.svg" width="100%" alt="Animated mockup of the Streamlit app: set target MOR, water absorption and shrinkage, get recipes, cost and CO2 for all three strategies at once">
</picture>


<br>

![lab batches](https://img.shields.io/badge/%F0%9F%A7%AA%20Lab%20batches-48-8A2BE2?style=for-the-badge)
![synthetic](https://img.shields.io/badge/%F0%9F%A7%AC%20Synthetic%20compositions-200-FE428E?style=for-the-badge)
![models](https://img.shields.io/badge/%F0%9F%A4%96%20Models%20screened-7-6C5CE7?style=for-the-badge)
![strategies](https://img.shields.io/badge/%F0%9F%8E%AF%20Inverse%20strategies-3-00B894?style=for-the-badge)
![fabricated](https://img.shields.io/badge/%F0%9F%8F%AD%20Recipes%20fabricated-18-E17055?style=for-the-badge)


## 🎬 See the framework in action

<table>
  <tr>
    <td width="50%">
      <p align="center"><img src="docs/graphics/parity_animated.gif" alt="Animated parity plots"/></p>
      <p align="center"><sub><b>Out-of-fold parity —</b> 88 predictions rain into three parity panels, the regression line draws itself and the LOO-skill badges fade in. Colour = |error|.</sub></p>
    </td>
    <td width="50%">
      <p align="center"><img src="docs/graphics/correlation_flip.gif" alt="Correlation heatmap morphing"/></p>
      <p align="center"><sub><b>The sign-flip, animated —</b> the correlation heatmap morphs from the full dataset (n=248) to the 48 lab batches only, pulsing on the AG98 / PotashF sign reversals that compositional closure causes.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <p align="center"><img src="docs/graphics/composition_space.gif" alt="Rotating 3D composition space"/></p>
      <p align="center"><sub><b>The training space, rotating —</b> 48 real lab batches (pink) embedded in the 200-composition synthetic cloud (violet), on the two most important raw materials vs MOR.</sub></p>
    </td>
    <td width="50%">
      <p align="center"><img src="docs/graphics/importance_race.gif" alt="Feature importance race"/></p>
      <p align="center"><sub><b>Which raw materials matter? —</b> the Random Forest's feature importances race to their final standings; AG98 and AG23 dominate.</sub></p>
    </td>
  </tr>
</table>

## 🔍 The idea

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/idea_concept_dark.svg">
  <img src="docs/graphics/idea_concept_light.svg" width="100%" alt="The idea: forward direction is solved, the inverse direction is this work, and cost &amp; CO2 break the tie among admissible recipes">
</picture>

## ⚙️ The pipeline, end to end

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/pipeline_flow_dark.svg">
  <img src="docs/graphics/pipeline_flow_light.svg" width="1000" alt="Animated pipeline flow: 48 lab batches → sign-constrained surrogate → 200 synthetic compositions → Random Forest forward model → 3 inverse strategies → 18 recipes fired & tested">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/steps_detail_dark.svg">
  <img src="docs/graphics/steps_detail_light.svg" width="100%" alt="What happens at each step: controlled operating window, domain-knowledge surrogate, forward model, inverse strategies, experimental validation">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/process_window_dark.svg">
  <img src="docs/graphics/process_window_light.svg" width="100%" alt="Fig. 2 — the experimental window: wet milling, pressing, drying and firing, all held constant so composition is the only variable">
</picture>

<p align="center"><sub><b>Fig. 2 —</b> The experimental window: milling → pressing → drying → firing, all held constant to isolate composition.</sub></p>

## 🎯 Three inverse strategies

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/strategies_dark.svg">
  <img src="docs/graphics/strategies_light.svg" width="100%" alt="The three inverse strategies: non-optimised nearest neighbour, cost + CO2 re-ranking, and TPE Bayesian optimisation with guardrails">
</picture>

## 📊 Results

<div align="center">

**Forward model — leakage-free nested LOO-CV (n = 48)**

![MOR](https://img.shields.io/badge/MOR_skill-%2B0.59-brightgreen?style=for-the-badge)
![WA](https://img.shields.io/badge/WA_skill-%2B0.57-brightgreen?style=for-the-badge)
![Shrinkage](https://img.shields.io/badge/Shrinkage_skill-%2B0.58-brightgreen?style=for-the-badge)
![vs linear](https://img.shields.io/badge/RF_vs_linear_MOR_MAE-%E2%88%9228.6%25_(p%3D2.3e%E2%88%924)-0984E3?style=for-the-badge)

**18 fabricated batches — absolute errors**

![MOR error](https://img.shields.io/badge/%F0%9F%92%AA%20MOR-0.120%E2%80%933.878_MPa-E17055?style=for-the-badge)
![WA error](https://img.shields.io/badge/%F0%9F%92%A7%20WA-0.013%E2%80%930.328_pp-0984E3?style=for-the-badge)
![Shrinkage error](https://img.shields.io/badge/%F0%9F%93%8F%20Shrinkage-0.000%E2%80%930.908_pp-8A2BE2?style=for-the-badge)

**Cost & CO₂ (12 optimised batches vs NN baseline)**

![cost](https://img.shields.io/badge/%F0%9F%92%B0%20Cost_fell-10_of_12_batches-00B894?style=for-the-badge)
![co2](https://img.shields.io/badge/%F0%9F%8C%B1%20CO2_fell-up_to_5.69%25-00B894?style=for-the-badge)
![both](https://img.shields.io/badge/%E2%9C%85%20Cost%2BCO2_NN_lowered_both-5_of_6_scenarios-FF6B9B?style=for-the-badge)

</div>

> [!TIP]
> **Cost+CO₂ NN lowered cost *and* CO₂ in 5/6 scenarios** — and the two zero-cost waste streams (ETP sludge, crushed fired tile) are functional raw materials → aligned with **UN SDGs 9, 12 & 13**.

<p align="center"><img src="docs/graphics/model_comparison.gif" alt="Animated forward-model comparison: mean LOO skill race across the architectures screened, Random Forest selected" width="88%"/></p>

<p align="center"><sub><b>Mean LOO skill, all architectures screened —</b> RF and CatBoost effectively tied (+0.578); RF retained as the production architecture. RF vs linear cuts MOR MAE by <b>28.6 %</b> (Wilcoxon p=2.3×10⁻⁴) and shrinkage MAE by <b>35.1 %</b> (p&lt;10⁻⁴); the 9.5 % WA reduction is not significant (p=0.096) — non-linearity's benefit is target-dependent.</sub></p>

<p align="center"><img src="docs/graphics/validation_panel.gif" alt="Animated validation panel: the six target scenarios appear, per-property error bars grow, benchmark badges fade in" width="92%"/></p>

<p align="center"><sub><b>Validation targets &amp; errors —</b> 6 targets × 3 strategies → <b>18 recipes fabricated &amp; fired</b>. Absolute errors: MOR 0.120–3.878 MPa, WA 0.013–0.328 pp, shrinkage 0.000–0.908 pp (bar = worst case, diamond = best case, own scale per property). 17/18 MOR errors within the ~4.7 % benchmark from other ML-guided inverse-design studies. Cost fell in <b>10/12</b> optimised batches (−0.02 % to −1.84 %); CO₂ fell in <b>6/12</b> (down to −5.69 %).</sub></p>

## 🖼️ Figures

<table>
  <tr>
    <td width="50%">
      <p align="center"><img src="docs/graphics/stripplot_animated.gif" alt="Synthetic vs experimental distributions, animated"/></p>
    </td>
    <td width="50%">
      <p align="center"><img src="docs/graphics/parity_animated.gif" alt="Parity plots, animated"/></p>
    </td>
  </tr>
  <tr>
    <td align="center"><sub><b>Fig. 3 —</b> Synthetic (n=200) vs experimental (n=48) distributions — the points settle in, group means draw and the Mann-Whitney U p-values fade up: both sources are statistically indistinguishable.</sub></td>
    <td align="center"><sub><b>Fig. 4 —</b> Parity plots, production Random Forest, leakage-free out-of-fold predictions on the pooled hold-out set (40 synthetic + 48 experimental = 88 points).</sub></td>
  </tr>
  <tr>
    <td width="50%">
      <p align="center"><img src="docs/graphics/importance_race.gif" alt="Feature importances, animated"/></p>
    </td>
    <td width="50%">
      <p align="center"><img src="docs/graphics/composition_space.gif" alt="Rotating 3D composition space"/></p>
    </td>
  </tr>
  <tr>
    <td align="center"><sub><b>Fig. 5 —</b> RF feature importances — AG98 (0.288) and AG23 (0.217) dominate.</sub></td>
    <td align="center"><sub><b>The training space —</b> 48 lab batches (pink) inside the 200-composition synthetic cloud (violet), on the two most important raw materials vs MOR.</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/graphics/correlation_flip.gif" alt="Correlation heatmaps morphing from full dataset to experimental only" width="70%"/></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><sub><b>Figs. 6 &amp; 7 —</b> Pearson correlations, full dataset (AG23 strongest single predictor, r=+0.68 MOR) morphing into the experimental-only view — potash feldspar &amp; AG98 sign reversals (closure/collinearity analysis in the paper).</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/graphics/pdp_morph.gif" alt="Partial dependence curves, synthetic to experimental marginalisation morph" width="85%"/></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><sub><b>Figs. 8 &amp; 9 —</b> Partial dependence of the production RF (each target min–max normalised): the curves first draw themselves marginalised over the synthetic compositions, then morph into the 48-batch experimental marginalisation — the step-like AG22 and crushed-tile responses persist.</sub></td>
  </tr>
</table>

## 🧱 Raw materials

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/raw_materials_dark.svg">
  <img src="docs/graphics/raw_materials_light.svg" width="100%" alt="Graphical table of the eight raw materials: role, wt% range bars, cost and CO2 factors, with the two zero-cost waste streams highlighted">
</picture>

<p align="center"><sub>Sourced from Akij Ceramics Ltd., Bangladesh; bounds set by production specifications. CO₂ factors are published LCA/EPD proxies (no Bangladesh-specific factors exist). Calibration spans: MOR <b>41.85–67.50 MPa</b>, WA <b>0.25–1.23 %</b>, shrinkage <b>10.18–11.88 %</b>.</sub></p>

## 🔁 Reproduce

Dependencies are version-pinned in [`requirements.txt`](requirements.txt) to reproduce the manuscript's numbers. **Note:** `xgboost`, `lightgbm` and `catboost` are required — the pipeline degrades to a different production model if they fail to import.

```bash
git clone https://github.com/Ashfakur1/Sinterra.git
cd Sinterra

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python generate_dataset.py       # domain-knowledge surrogate → 200 synthetic compositions
python train_forward_model.py    # forward model training + leakage-free nested LOO-CV
python inverse_design.py         # run the three formulation strategies
python scripts/generate_readme_gifs.py   # regenerate the README's animated GIFs
streamlit run streamlit_app.py   # decision-support web app
```

<details>
<summary><b>🗂️ Data & model files (where each result lives)</b></summary>
<br>

| File | What it is |
|------|------------|
| [`lab_batches_raw.csv`](lab_batches_raw.csv) | 48 experimental calibration batches |
| [`data/dataset.csv`](data/dataset.csv) | 48 experimental + 200 synthetic compositions |
| [`data/experimental_loo_cv_results.csv`](data/experimental_loo_cv_results.csv) | per-fold leakage-free LOO metrics |
| [`data/parity_data.csv`](data/parity_data.csv) | out-of-fold predictions (parity plots) |
| [`data/leakage_and_augmentation_ablation.csv`](data/leakage_and_augmentation_ablation.csv) | leakage & no-synthetic-augmentation checks |
| [`data/linear_vs_nonlinear_wilcoxon.csv`](data/linear_vs_nonlinear_wilcoxon.csv) | paired Wilcoxon tests (RF vs linear) |
| [`Validation/`](Validation/) | recommended compositions per target scenario |
| [`models/forward_model.joblib`](models/forward_model.joblib) | trained production model |

```
Sinterra/
├── generate_dataset.py          # domain-knowledge surrogate + synthetic augmentation
├── train_forward_model.py       # forward models, nested LOO-CV, parity & importance data
├── inverse_design.py            # NN / cost+CO2 re-ranking / TPE Bayesian optimisation
├── streamlit_app.py             # decision-support web application
├── price_loader.py              # cost & CO2 emission-factor loaders
├── lab_batches_raw.csv          # 48 experimental calibration batches
├── requirements.txt             # pinned dependencies
├── scripts/generate_readme_gifs.py  # regenerates the README's animated graphics
├── data/                        # datasets, LOO-CV results, correlations, ablations
├── models/                      # trained forward model (joblib) + feature columns
├── Validation/                  # recommended compositions per target scenario
├── docs/figures/                # paper figures used in this README
└── docs/graphics/               # the README’s animated graphics
```

</details>

## ⚠️ Limitations

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graphics/limitations_dark.svg">
  <img src="docs/graphics/limitations_light.svg" width="100%" alt="Limitations: lab-scale proof, WA as relative gauge, dataset scale, CO2 LCA proxies, scalarised objective">
</picture>

<details>
<summary><b>📚 Citation</b></summary>
<br>

```bibtex
@article{salehin2026inverse,
  title   = {Inverse Design and Experimental Validation of Optimized Ceramic Tile
             Compositions Using Machine Learning and Multi-Objective Optimization},
  author  = {Salehin, Md Ashfakur and Rahman, Md. Shamimur},
  journal = {Integrating Materials and Manufacturing Innovation},
  publisher = {Springer},
  year    = {2026},
  doi     = {10.1007/s40192-026-00484-z}
}
```

</details>

## 🙏 Acknowledgements

Thanks to **Akij Ceramics Ltd., Mymensingh, Bangladesh** for providing the raw materials and manufacturing facilities used in this study.

## 📫 Contact

<p align="center">
  <a href="mailto:ashfakursalehin154@gmail.com"><img src="https://img.shields.io/badge/Email-EA4335?style=flat-square&logo=gmail&logoColor=white" alt="Email"/></a>
  <a href="https://github.com/Ashfakur1"><img src="https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://www.linkedin.com/in/md-ashfakur-salehin"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="https://orcid.org/0009-0008-8000-4162"><img src="https://img.shields.io/badge/ORCID-A6CE39?style=flat-square&logo=orcid&logoColor=white" alt="ORCID"/></a>
</p>

<p align="center"><sub>Corresponding author: Md Ashfakur Salehin, Dept. of Ceramic & Metallurgical Engineering, RUET, Rajshahi 6204, Bangladesh</sub></p>

<p align="center">
  <img src="docs/graphics/footer_wave.svg" width="100%" alt="Predict · Recommend · Validate"/>
</p>
