# Sentiment Labelled Sentences

Source: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

Citation: Kotzias, D. (2015). Sentiment Labelled Sentences. UCI Machine Learning Repository. https://doi.org/10.24432/C57604

UCI lists a Creative Commons Attribution 4.0 International license.

The ZIP is the original downloaded archive. The three extracted text files are unchanged source bytes: amazon_cells_labelled.txt, imdb_labelled.txt and yelp_labelled.txt. Each contains 1,000 labelled sentences, with 500 negative (0) and 500 positive (1). Two IMDb records span multiple physical lines; the notebook parser combines the continuation text rather than dropping these records or treating quotation marks as CSV syntax.

The notebook collects these files automatically when missing. A first download needs internet access; later runs reuse validated local files or restore them from the ZIP. Cleaning happens in memory, leaving the original source files unchanged.

The dataset deliberately contains clearly polar sentences and balanced labels. It does not estimate real positive/negative prevalence, include a neutral class or represent any specific business's current reputation.

The source fingerprints, model settings and evaluation details are recorded in outputs/text_mining/analysis_manifest.json in the project root.
