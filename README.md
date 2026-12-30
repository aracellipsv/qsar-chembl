# EGFR QSAR: how well can structure predict potency, and where does it stop?

A regression model that predicts the potency of small molecules against EGFR from
their structure alone, built on public ChEMBL data — together with an explicit
account of how much of its apparent accuracy survives an honest evaluation.

## The problem

EGFR is a receptor tyrosine kinase that drives cell proliferation, and a validated
oncology target: gefitinib, erlotinib and osimertinib are all EGFR inhibitors. Over
three decades the literature has accumulated thousands of measured potencies for it,
which makes it a good place to ask a question that matters in any drug discovery
project: **given a molecule nobody has tested yet, how much does a model trained on
published data actually tell you?**

The short answer found here: a random forest on Morgan fingerprints predicts pIC50
with an RMSE of 0.73 log units under a random split, 0.84 under a scaffold split, and
the measurements it is trained on disagree with each other by 0.30. Those three
numbers, read together, say more than any one of them.

## The data

All IC50 values measured against human EGFR (CHEMBL203) in binding assays, downloaded
from the ChEMBL REST API:

```bash
python scripts/download_chembl.py --target CHEMBL203
```

Three filters are applied at the query itself, each one avoiding a specific way of
mixing quantities that are not comparable:

| Filter | Why |
| --- | --- |
| `standard_type=IC50` | Mixing IC50 with Ki would put two different quantities in one target column |
| `assay_type=B` | Binding assays only, so functional and cell-based readouts stay out |
| `pchembl_value` not null | ChEMBL's own −log10(molar) conversion, rather than converting units by hand |

That returns **18,123 measurements** covering **10,407 distinct compounds**. The raw
CSV is not tracked by git; the script above rebuilds it.

### Cleaning

`src/data.py` turns measurements into compounds. The unit of observation changes: a
row stops being *an experiment someone published* and becomes *what is known about a
molecule*.

1. **Standardise the structure.** Salts and counter-ions are stripped, charges
   neutralised and the SMILES canonicalised, so that a free base and its
   hydrochloride are recognised as one compound rather than two. 17 structures RDKit
   could not parse are dropped here.
2. **One value per compound.** The **median** of its measurements, not the mean, so a
   single outlying report does not drag the label.
3. **Quantify the disagreement.** For every compound measured more than once, the
   standard deviation of its values is recorded. Compounds whose replicates disagree
   by more than one log unit are discarded.

Every step is logged to [`results/cleaning_audit.csv`](results/cleaning_audit.csv).

**Final dataset: 9,803 compounds**, spanning 3,544 distinct Bemis-Murcko scaffolds.

### The number that sets the ceiling

3,117 compounds carry more than one measurement, and their **median within-compound
standard deviation is 0.30 log units**. Independent laboratories measuring the same
molecule against the same target disagree by that much.

No model can be more accurate than the data it is trained on. Every error below is
compared against this 0.30, not against zero.

![Distribution of pIC50](results/figures/pic50_distribution.png)

## What I did

Two molecular representations, deliberately chosen to be opposites:

- **10 physicochemical descriptors** (molecular weight, logP, TPSA, H-bond donors and
  acceptors, rotatable bonds, rings, fraction of sp3 carbons). Few, and each one means
  something a medicinal chemist can act on.
- **Morgan fingerprints**, 2048 bits, radius 2. They encode which substructures are
  present and work far better — at the cost of being uninterpretable, since bits
  collide and no single bit maps to one substructure.

Three models, evaluated by 5-fold cross-validation:

- **`DummyRegressor`** predicting the training median. Without this reference an R² of
  0.49 looks respectable; next to a baseline it is the only way to show a model has
  learned chemistry rather than the average.
- **Ridge regression**, the honest linear option.
- **Random forest**, 300 trees.

And two splitting schemes, which is where the real question lives:

- **Random 5-fold.** Close analogues of a test compound sit in the training set, so the
  model interpolates inside series it already knows.
- **Scaffold 5-fold** (`GroupKFold` over Bemis-Murcko scaffolds). No scaffold appears on
  both sides, so the model has to generalise to skeletons it has never seen. This is
  the question a project team actually asks.

## Results

RMSE in pIC50 log units, mean ± SD across the five folds:

| Representation | Model | RMSE (random) | RMSE (scaffold) | R² (random) | R² (scaffold) |
| --- | --- | --- | --- | --- | --- |
| — | Dummy (median) | 1.32 ± 0.02 | 1.32 ± 0.02 | −0.01 | −0.01 |
| Descriptors | Ridge | 1.21 ± 0.02 | 1.21 ± 0.05 | 0.16 | 0.15 |
| Descriptors | Random forest | 0.94 ± 0.02 | 1.07 ± 0.07 | 0.49 | 0.34 |
| Morgan | Ridge | 0.84 ± 0.01 | 0.96 ± 0.05 | 0.60 | 0.47 |
| Morgan | **Random forest** | **0.73 ± 0.02** | **0.84 ± 0.04** | **0.69** | **0.59** |

Full table in [`results/metrics.csv`](results/metrics.csv).

![Random versus scaffold split](results/figures/random_vs_scaffold.png)

Three things are worth pulling out of that table.

**The representation matters more than the algorithm.** Ridge on Morgan fingerprints
(0.84) beats a random forest on descriptors (0.94). A linear model with a good
representation outperforms a non-linear model with a poor one — which is the opposite
of where effort usually goes.

**Ten global properties are not enough, but they are not nothing.** Ridge on
descriptors barely improves on the dummy (1.21 against 1.32), while a random forest on
the same ten columns reaches 0.94. The information is there; the relationship is not
linear. Molecular weight and logP describe whether a molecule looks like a drug, not
whether it fits in the ATP pocket of EGFR.

**The variance across folds triples under the scaffold split**, from ±0.015 to ±0.044
in RMSE and from ±0.016 to ±0.051 in R². Performance on new chemistry depends heavily
on *which* new chemistry. For anyone deciding whether to trust the model on a fresh
series, that spread matters as much as the mean.

![Predicted versus measured on unseen scaffolds](results/figures/parity_scaffold_split.png)

The parity plot shows the error structure that the summary statistics hide. Predictions
collapse towards the middle: compounds measured above pIC50 9 are predicted around 8,
and the weakest ones are predicted too high. This is regression to the mean, and it is
the single most consequential failure mode here, because the compounds a project cares
about are precisely the ones at the potent end.

## Limitations

What this model cannot tell you, and why.

**It is roughly three times noisier than the experiment itself.** 0.84 against a 0.30
replicate noise floor. The gap is real room for improvement, but 0.30 is the floor:
a model reporting an RMSE near it should be suspected of leakage, not celebrated.

**The scaffold split is still optimistic.** With 9,803 compounds over 3,544 scaffolds —
2.8 compounds per scaffold — Murcko scaffolds are fine-grained enough that a test
compound can have a near-neighbour in training whose skeleton differs by one ring.
The split separates exact scaffolds, not chemical families. A realistic estimate for a
genuinely new series is therefore worse than 0.84, and this dataset cannot say by how
much.

**The training data is biased towards potent compounds.** Median pIC50 is 7.05, and
the distribution leans heavily towards actives. That is not what chemical space looks
like; it is what the literature publishes. Nobody writes a paper about fifty
compounds that did nothing. Applied to a screening library full of inactives, the
model would be working outside the distribution it was fitted on.

**The reproducibility filter is not neutral.** The 604 compounds discarded for
disagreeing by more than one log unit carried 4.3 measurements each on average,
against 1.6 across the dataset. Those are the reference compounds, the most studied
and often the most potent ones. Filtering on reproducibility preferentially removes
exactly the molecules that appear in every paper.

**IC50 is assay-dependent in a way the target variable hides.** For ATP-competitive
kinase inhibitors, IC50 shifts with the ATP concentration used, and that varies
between laboratories. Part of the 0.30 noise floor is not measurement error at all —
it is different experiments measuring subtly different things, pooled into one column.

**Predictions are compressed towards the mean.** The parity plot above makes this
plain: the model rarely predicts above 9, so the most potent compounds — the ones
worth finding — are systematically underestimated. A model used to rank candidates
would under-rate exactly the molecules a project is looking for.

**The model is not interpretable.** The best configuration runs on 2048 hashed bits
where distinct substructures collide. Knowing that bit 1375 carries weight suggests no
chemistry. The descriptor models are interpretable and clearly worse; that trade-off
is quantified in the table above, not assumed.

**One target, one assay type, no prospective validation.** Nothing here has been
tested against compounds measured after the dataset was built, which is the only
evaluation that fully rules out subtle leakage.

## Reproducing this

```bash
conda env create -f environment.yml
conda activate qsar-chembl

python scripts/download_chembl.py      # ~18k rows into data/raw/
python scripts/prepare_dataset.py      # cleaning + audit trail
python scripts/train_models.py         # metrics and figures
```

Data is never committed: the scripts rebuild it. The full run takes a few minutes,
most of it the random forest on fingerprints.

## Repository layout

```
qsar-chembl/
├── data/                    # not tracked; rebuilt by the scripts
│   ├── raw/                 # ChEMBL download
│   └── processed/           # one row per compound
├── notebooks/
│   └── 01_exploration.ipynb # exploration only
├── src/
│   ├── data.py              # cleaning and aggregation
│   ├── descriptors.py       # descriptors and Morgan fingerprints
│   └── splits.py            # Murcko scaffolds for the grouped split
├── scripts/                 # the reproducible pipeline
└── results/
    ├── cleaning_audit.csv   # rows removed at each step
    ├── metrics.csv          # all 12 model/split combinations
    └── figures/
```

Notebooks explore; scripts produce. Anything that needs to be repeatable lives in
`src/` and `scripts/`.

## Data source

Bioactivity data from [ChEMBL](https://www.ebi.ac.uk/chembl/) (EMBL-EBI), target
CHEMBL203, accessed December 2026.
