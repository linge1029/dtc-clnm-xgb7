# CLNM prediction in older patients with DTC

An English-language Streamlit research calculator for cervical lymph node metastasis (CLNM) in differentiated thyroid cancer (DTC). Regional lymph node positivity was the study's proxy for CLNM. Central and lateral cervical nodes were not distinguished.

## Scope and privacy

Exploratory internal evaluation only. The development split was selected after exploring random seeds, and test results had previously been viewed. The model has not undergone external validation. Do not use it for diagnosis or treatment decisions. Use only simulated or appropriately de-identified examples. Inputs are sent to the Streamlit server for inference. This repository contains no individual patient records.

## Run

Use Python 3.12 in an isolated environment and run the following from the repository root.

```shell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Community Cloud, select this repository, the main branch, app.py and Python 3.12. No secrets or additional data files are required. The optional .streamlit/config.toml sets a light theme. Run `python smoke_test.py` to check the model and example predictions locally.

## Model

The locked 220-tree XGBoost 3.0.0 classifier uses age (60–90 years), sex, histological type, tumor size (0.1–50.1 cm, continuous), tumor extension, multifocality and AJCC 6th edition M category. The ranges reflect the study dataset. The model uses a classification threshold of 0.410. A threshold crossing is not a clinical recommendation.

The saved JSON booster and preprocessing specification reproduce the fitted model without retraining. Five categorical inputs are one-hot encoded. Age and size pass through unchanged. XGBoost calculates exact tree SHAP contributions in raw log-odds. Dummy-variable contributions are summed by original predictor. The force plot displays probability ticks via the inverse logit. The widths of colored segments represent absolute contributions on the log-odds scale.

## Verification

The exported implementation reproduced all 3,333 classifications from the locked research pipeline and the maximum absolute probability difference was zero in the local paired test. This tests software consistency only.

The prefilled example (age 65, female, PTC, 2 cm, intrathyroidal, unifocal, M0) produces 21.460%. Changing age to 73, size to 5 cm, extension to extrathyroidal and multifocality to yes produces 66.175%.

