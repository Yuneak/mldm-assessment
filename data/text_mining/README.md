# Sentiment Labelled Sentences

Source: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

Citation: Kotzias, D. (2015). Sentiment Labelled Sentences. UCI Machine Learning Repository. https://doi.org/10.24432/C57604

UCI lists a Creative Commons Attribution 4.0 International license.

The ZIP is the original downloaded archive. The three extracted text files are unchanged source bytes: amazon_cells_labelled.txt, imdb_labelled.txt and yelp_labelled.txt. Each contains 1,000 labelled sentences, with 500 negative (0) and 500 positive (1). The IMDb file has 1,000 physical records. Two contain an embedded Unicode NEXT LINE character. The notebook splits on file newline delimiters so those characters remain inside their records.

The notebook downloads the public UCI ZIP first and verifies the three files in memory. If the download or verification fails, it checks and uses the local text files. The ZIP kept here is a source archive. Cleaning happens in memory, leaving the original source files unchanged.

The dataset deliberately contains clearly polar sentences and balanced labels. It does not estimate real positive/negative prevalence, include a neutral class or represent any specific business's current reputation.

The source fingerprints, model settings and evaluation details are recorded in outputs/text_mining/analysis_manifest.json in the project root.
