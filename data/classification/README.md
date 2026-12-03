# Online Shoppers Purchasing Intention

Source: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

Dataset citation: Sakar, C., & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

License listed by UCI: Creative Commons Attribution 4.0 International.

The original UCI ZIP and extracted CSV are kept here. The CSV contains 12,330 sessions and 18 columns. Original source values have not been edited. The notebook downloads the public UCI ZIP first, reads the CSV in memory, and verifies its SHA-256 hash. If the download or verification fails, it checks and uses the local CSV. The ZIP kept here is a source archive.

The main analysis excludes PageValues because the availability of its transaction-related measurement at prediction time is uncertain. A separate validation-only experiment examines its influence. The remaining session summaries are analysed retrospectively, without a claim of real-time readiness.

The source fingerprint, split definitions, software versions and model settings are recorded in outputs/classification/analysis_manifest.json in the project root. Identical main-feature patterns stay in the same split and cross-validation fold.
