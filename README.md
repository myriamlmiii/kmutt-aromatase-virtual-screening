# KMUTT · Aromatase virtual screening

**5,308 curated records · 51,837 compounds screened · 0.978 reported ROC AUC**

At King Mongkut’s University of Technology Thonburi in Bangkok, I worked on a machine learning study of aromatase. This repository shares the public findings and a reproducible visualization. The two counts refer to separate collections.

[Open the notebook](overview.ipynb) · [See the three public values](summary.json)

![Curated record and library counts beside the reported ROC AUC](overview.png)

## Study overview

```mermaid
flowchart TD
  A["5,308 curated records"] --> B["Model evaluation"]
  B --> C["Reported ROC AUC · 0.978"]
  B --> D["Virtual screening study"]
  E["51,837 compounds"] --> D
  D --> F["Research follow-up · unpublished"]
```

**Project tools** · Python, Jupyter, scikit-learn, RDKit, AutoDock Vina, GROMACS, CHARMM36 and GAFF2.

## Reproduce the public plots

```sh
conda env create -f environment.yml
conda activate kmutt-summary
jupyter lab overview.ipynb
```

Run the notebook from the repository root. It reads only the aggregate JSON file and recreates the plots without network access.

## Interpretation

ROC AUC measures ranking performance. A value of 0.978 does not imply 97.8% classification accuracy or establish performance on previously unseen scaffolds. No scaffold-disjoint result is claimed here.

The public summary cannot support a cross-validation distribution, an independent split audit or a feature importance plot. The original records, structures, model artifacts, individual scores and unpublished manuscript material remain private.

## Separate validation example

[Run the group split example](validation_example.py) with `python validation_example.py`. It creates 500 random numeric observations in 50 fictional groups. The demonstration keeps related observations together in five-fold cross-validation. Each split checks group overlap, fits preprocessing on the training partition and computes permutation importance on the held-out partition.

For a scaffold-disjoint evaluation the grouping key would have to be a verified scaffold ID. The example uses invented groups to test that separation logic. The plot below and [fold scores](synthetic_folds.json) describe only the example. They provide no evidence for the study’s 0.978 result.

![Feature importance on synthetic data only](synthetic_importance.png)
