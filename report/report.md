# Task 1 Clustering analysis
## Title
Customer segmentation using purchasing behaviour to support targeted engagement

## Introduction
Customers differ in how much they spend, how often they purchase and which channels they use. Treating everyone as one audience may overlook these differences. My aim was to explore whether the available customer records support useful behavioural groups, rather than assume that a particular marketing segmentation already exists. The research question was: what segments can be identified from purchasing behaviour, how consistently do two clustering methods recover them, and how could the findings inform business decisions?

I compared K-means with Ward hierarchical clustering. Both group observations using numerical similarities, but they construct their solutions differently. K-means adjusts group centres, whereas Ward repeatedly merges groups while limiting the increase in within-group variation (Ward, 1963). Comparing them allowed me to examine whether a useful distinction survives a change of method. I also checked sensitivity to sampling and feature preparation, because a visually appealing result alone would not establish a dependable segmentation.

The analysis uses Python and scikit-learn. I kept the original data unchanged and saved the figures, profiles, settings and source fingerprint. This makes the decisions traceable, while recognising that reproducibility does not automatically make a segmentation commercially useful. The outcome is a proposal for testing differentiated engagement, rather than evidence that a campaign has already improved revenue.

## Datasets
I selected Customer Personality Analysis because it contains spending, purchase-channel activity, recency, household details and campaign responses without requiring existing segment labels. The source file contains 2,240 customer records and 29 columns. The publisher describes spending across six categories over the previous two years and identifies customer segmentation as a suitable use (Patel, 2021). The company, currency, precise sampling frame and common observation date are not fully established by the available description, limiting population-level claims.

The notebook collects the public Kaggle ZIP automatically into data/clustering and validates the expected CSV structure. Existing checked files are reused, while missing CSVs can be restored from the saved archive. Recording a SHA-256 fingerprint identifies the exact source bytes used. The audit found 24 missing income values, no repeated IDs and no completely duplicated rows. However, 182 records repeat an earlier profile when ID is ignored. Different IDs do not prove different underlying people, but matching characteristics do not prove duplication either, so I retained these records and tested their influence later.

[[EVIDENCE:c1_data|Figure 1.1. Executed notebook evidence for customer-data loading and quality checks.]]

The records contain information that could support intrusive profiling if used carelessly. I excluded IDs from clustering, kept individual assignments local and used personal attributes only for aggregate description. Behavioural features can still reflect unequal access or resources. Consequently, these groups should not automatically determine service quality, discriminatory prices or exclusion from offers. Public availability does not establish consent for every operational use.

## EDA and data preprocessing
I first examined distributions and correlations rather than immediately fitting a model. Spending is right-skewed: median total spending is 396, compared with a mean of approximately 606 and a maximum of 2,525 in source currency units. Large values can disproportionately affect squared distances. Purchase counts show lower- and higher-activity concentrations, but a single histogram cannot establish the number of multidimensional clusters. Recency spans 0–99 days and is relatively evenly distributed. Website visits have a median of six per month.

[[FIG:outputs/clustering/01_distributions.png|Figure 1.2. Distributions used to investigate skew, unusual values and differences between measures.]]

Spending categories are positively correlated, suggesting that including every category could repeatedly emphasise overall spending. I therefore selected six features: TotalSpend, TotalPurchases, Recency, NumWebVisitsMonth, WebShare and CatalogShare. TotalPurchases sums the recorded website, catalogue and store counts. The shares describe channel mix relative to that total. I omitted StoreShare because, when purchases are recorded, it is determined by the other two shares. This represents purchasing intensity and channel use, while leaving product-category preferences for later interpretation.

Six customers have zero summed purchases. I replaced the undefined channel shares with zero so their remaining behaviour could be analysed. That encoding combines two meanings: no recorded purchases and no purchases in a particular channel. It therefore needs caution during interpretation. Three customers have discount-purchase counts exceeding channel totals, so I did not assume that dividing those measures gives a reliable discount share. The documentation does not fully confirm matching measurement periods across all counts.

[[EVIDENCE:c1_prepare|Figure 1.3. Feature construction and the executed comparison of skew before and after logging.]]

I applied log(1 + value) to spending, total purchases and website visits, then standardised all six features. Logging compresses extremes while retaining zeros; standardisation prevents units alone from dominating distances. It does not guarantee equal substantive influence, especially where features remain correlated. Spending skew changed from 0.861 to -0.371. However, website-visit skew changed from 0.208 to -1.021, showing that logging did not improve every distribution. I retained the declared version and assessed an unlogged alternative instead of claiming that all variables became normally distributed.

Income was not an input, so its missing values remained missing in profile summaries. I also excluded the constant Z_CostContact and Z_Revenue fields. Approximate age was calculated relative to 2014, the latest enrolment year, and three ages outside 18–100 were flagged. That range is a screening choice and 2014 is an assumed reference, not a confirmed measurement date. Age does not affect the clusters, and flagged ages did not cause otherwise usable purchasing records to be removed.

## Models
K-means assigns customers to their nearest centre and updates the centres to reduce within-cluster squared distances. I used the documented scikit-learn implementation (scikit-learn developers, n.d.-a), with k-means++ initialisation, 30 starts, at most 500 iterations, a tolerance of 0.0001 and seed 42. Multiple starts reduce dependence on an unfortunate initial arrangement. K-means is practical for these numerical features and can assign new records using frozen preparation and centres. However, it favours compact groups and is sensitive to extreme values, scaling and the selected features.

Ward clustering begins with individual observations and successively merges groups with the smallest increase in within-group variation. I used Euclidean distance. Its hierarchy offers a second view of structure without random starting centres, but early merges cannot be reversed. It is more demanding as the dataset grows and does not provide a native prediction rule for future customers. Importantly, both approaches favour variance-based compact groups; their agreement would not validate every other possible clustering geometry.

I tested two through eight clusters for each method. My main selection rule was the highest full-data silhouette among solutions whose smallest group contains at least 5% of customers. The size rule is a practical choice against tiny engagement segments, rather than a universal statistical requirement. Silhouette compares within-group cohesion with the nearest alternative group (Rousseeuw, 1987). I also reported Davies–Bouldin, where lower is preferred, and Calinski–Harabasz, where higher is preferred. These internal measures describe geometric structure, not accuracy against verified customer types.

[[EVIDENCE:c1_models|Figure 1.4. Model configurations and executed results from the cluster-count comparison.]]

All 14 candidates passed the size constraint. Both methods selected two clusters. I used inertia and a truncated Ward dendrogram as supporting views, recognising that inertia generally decreases when more centres are added. The dendrogram's displayed leaves describe a shortened hierarchy, not a decision to select that many clusters. I also used PCA only for plotting: the models and evaluations still use all six features.

## Results analysis and discussion
[[TABLE:clustering_metrics|Table 1.1. Comparison of the selected two-cluster solutions.]]

K-means had silhouette 0.322, compared with 0.304 for Ward, and was also preferred by the other two internal measures. The advantage is modest. PCA preserved 70.2% of the prepared-feature variation in two coordinates and showed broadly different regions, but not two isolated clouds separated by a large empty gap. Boundary customers therefore should not be treated as unambiguous representatives of fundamentally different types.

[[FIG:outputs/clustering/06_pca_clusters.png|Figure 1.5. The same PCA coordinates coloured by each method's assignments.]]

After naming each method's groups from lower to higher median spending, 1,989 customers received matching assignments and 251 differed. Cross-method Adjusted Rand Index was 0.602. ARI adjusts partition agreement for chance and is not a percentage accuracy. K-means had about 0.31% negative individual silhouette values, versus 5.98% for Ward, giving another reason to examine Ward boundary assignments carefully.

[[EVIDENCE:c1_stability|Figure 1.6. Executed stability and sensitivity results qualifying the preferred segmentation.]]

The perturbation checks strengthened the case for K-means. Five seeds recovered identical partitions. Across five 80% subsamples, its mean ARI against the corresponding full-data assignments was 0.986, with a range of 0.956–1.000. Ward averaged 0.747, ranging from 0.611–0.947. These are consistency checks, not estimates of predictive performance on unseen customers. They suggest that Ward depends more strongly on which records are present.

Feature decisions still mattered. Removing website visits gave ARI 0.686 for K-means and 0.875 for Ward. Omitting logging gave 0.735 and 0.436. Keeping one occurrence of each non-ID profile left 2,058 records; K-means assignments for retained customers were identical, while Ward's ARI was 0.741. Thus, stability under random starts does not establish independence from analyst choices. The three-cluster alternatives also had lower silhouettes, 0.273 and 0.231, so extra detail was not supported by the declared main criterion.

[[TABLE:customer_profiles|Table 1.2. K-means profiles in original units; spending currency is unspecified.]]

The preferred solution divides 1,158 lower-spending customers from 1,082 higher-spending customers. Median spending is 71 versus 1,067.5, and median summed purchases are six versus 19. The higher-spending group represents 48.3% of customers but 88.4% of recorded spending. This is commercial concentration, not evidence of profit, because costs and margins are unavailable.

The lower-spending group has more monthly website visits, seven versus four, and a higher median web purchase share, 36.4% versus 28.6%. A higher proportion does not necessarily mean a larger absolute number of online purchases. Catalogue shares differ more clearly, with medians of zero and 23.8%. These patterns suggest investigation of browsing and channel needs, without proving checkout problems or the best contact method.

Median recency is almost identical at 49 and 51 days. I therefore avoided labels such as inactive or churn risk. Latest-campaign response is 10.0% versus 20.1%, an additional association because response did not form the clusters. It does not demonstrate that targeting the higher-spending group doubles campaign effectiveness. Product profiles show higher spending across categories, suggesting a broad intensity split rather than distinct product-specialist segments.

## Conclusions
The analysis answers the research question with a reproducible two-group behavioural segmentation, with K-means better supported by internal scores and sampling consistency. Its practical value remains a hypothesis. First, I would compare different engagement approaches within each segment against randomly assigned controls, measuring additional purchases, margin after offer costs and opt-outs. Second, I would investigate the browsing-to-purchasing gap before deciding whether an online assistance intervention is appropriate. Similar recency gives no strong basis for a segment-specific churn programme.

Before rollout, I would compare this segmentation with a simpler spending-based rule and repeat the analysis on later customers. The extra modelling is worthwhile only if it improves decisions beyond that baseline. Personal information should remain restricted, and exclusionary or unfair effects need review. The groups provide evidence for controlled business experiments, not permanent identities or guaranteed revenue gains.

This distinction also changes how I would present the findings to a stakeholder. A segment name should describe the observed profile, such as lower purchasing activity, rather than imply low loyalty or low worth. Individual customers close to the boundary may move when the sample or preparation changes. I would therefore use the profiles to frame aggregate questions and proportionate pilots, rather than make consequential decisions from an isolated label. The comparison has value precisely because it shows both a repeatable broad pattern and the limits of that pattern.

## References
Patel, A. (2021). Customer personality analysis [Data set]. Kaggle. https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

scikit-learn developers. (n.d.-a). Clustering. https://scikit-learn.org/stable/modules/clustering.html

Ward, J. H., Jr. (1963). Hierarchical grouping to optimize an objective function. Journal of the American Statistical Association, 58(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845

# Task 2 Classification analysis
## Title
Predicting purchasing outcomes from online shopping sessions

## Introduction
A website may record many visits but relatively few purchases. A useful classification model should therefore identify purchasing sessions rather than simply obtain high accuracy by predicting no purchase for everyone. My research question was: how well can logistic regression and random forest distinguish purchasing from non-purchasing sessions without PageValues, and what trade-offs arise when identifying purchasers?

Sakar et al. (2019) investigated purchasing intention using session and clickstream information. That work provides the application context, but my experiment is narrower: I compare two conventional classifiers on the supplied session summaries. I treat the analysis as retrospective because some completed-session measures may not be available at an early intervention point. Predicting which recorded sessions ended in a purchase is different from demonstrating a deployable real-time system or showing that an offer would change behaviour.

I selected logistic regression as a relatively simple model and random forest as a method able to capture nonlinear relationships and interactions. Random forest combines randomised decision trees rather than relying on one tree's decisions (Breiman, 2001). My intention was to compare ranking performance, decision errors and probability reliability, rather than assume that a more complex model is preferable for every purpose.

## Datasets
I used Online Shoppers Purchasing Intention from UCI. It contains 12,330 sessions, 17 possible predictors and the Revenue outcome. UCI describes a one-year collection in which sessions belong to different users (Sakar & Kastro, 2018). Predictors include page-category counts and durations, bounce and exit rates, month, visitor type and technical categories. Revenue was mapped to one for purchase and zero for no purchase. The notebook downloads and validates the original archive automatically into data/classification and records its fingerprint.

[[EVIDENCE:c2_data|Figure 2.1. Executed data audit identifying the outcome balance and repeated source records.]]

There are no missing values, but 125 rows repeat an earlier complete record. I retained them because identical measurements need not imply the same underlying user. Instead, identical values of the main predictors were grouped together during splitting. This avoids direct feature-pattern overlap while preserving the source records. It cannot address every shared collection process or near-duplicate session, since detailed user identifiers and full timestamps are not provided.

Browsing data can support intrusive targeting, and region or device categories may proxy differences in access or circumstances. I did not infer personal motives or sensitive traits. Any operational use would require a clear purpose, consent and appropriate retention, alongside checks for unequal service effects. A purchase score should not automatically determine pricing or access to assistance. The historical sample and uncertain collection context also limit transfer to a different website or period.

## EDA and data preprocessing
The target is imbalanced: 1,908 sessions purchased and 10,422 did not, giving a purchase rate of 15.5%. An always-no-purchase rule achieves approximately 84.5% accuracy without identifying any purchaser. This is why I did not use accuracy as the main model-selection measure. I explored training distributions and visitor patterns, keeping the final test outside feature investigation. Page counts and durations have long tails, while related measures can be correlated. Large non-negative sessions were retained rather than declared errors merely because they were unusual.

[[FIG:outputs/classification/01_training_eda.png|Figure 2.2. Training-only outcome balance, page counts and visitor purchase rates.]]

The main models exclude PageValues. UCI describes this as an average page value related to transactions, but I could not establish the availability of its recorded value at the intended decision time. This is a timing concern rather than proof of leakage in every use. Excluding it leaves 16 predictors, although remaining session summaries still need an availability audit before early-session prediction.

I created approximately 60% training, 20% validation and 20% test partitions using stratified group folds. Matching main-feature patterns stay together, including any differing outcomes. The resulting sizes were 7,398, 2,466 and 2,466, with purchase shares close to 15.5% in each. Stratification preserves the class mix; it does not rebalance the dataset to equal classes. Training supports fitting and parameter comparison, validation supports threshold selection, and the final test supports reporting after choices are fixed.

[[EVIDENCE:c2_prepare|Figure 2.3. Group-separated split counts and the executed preprocessing dimensions.]]

I treated month, operating system, browser, region, traffic type, visitor type and weekend as categorical. A numerical browser code is not a meaningful quantity, so one-hot encoding is more appropriate than treating larger codes as larger amounts. Six counts and durations were log-transformed, while numerical features were standardised. The forest does not require scaling, but using common preparation makes the comparison consistent. The training preview transformed 16 predictors into 71 columns because categorical indicators expand the feature table.

Preparation was placed inside each model pipeline, so cross-validation folds learn their own vocabulary of categories, imputation values and scaling parameters. This follows the principle that held-out data should not set learned preprocessing choices (scikit-learn developers, n.d.-b). Missing-value handling was retained for completeness, although none was required for the current file. I did not oversample before splitting or alter evaluation prevalence. Instead, class weighting was compared during training, allowing purchase records more influence without copying test examples into training.

## Models
Logistic regression models an additive relationship between the prepared predictors and purchase log-odds. It offers a clear baseline, but can miss relationships that require interactions or more flexible shapes. I compared C values of 0.1, one and ten, with and without balanced class weights. Smaller C imposes stronger regularisation. I allowed 2,000 iterations and used seed 42. This produced six configurations.

For random forest, I used 150 trees and compared maximum depth eight or unrestricted, minimum leaf sizes two or eight, and balanced versus unweighted classes. These eight configurations vary flexibility and the influence of minority cases. Combining trees reduces dependence on one partition, but does not remove overfitting or guarantee calibrated probabilities. I used one computational thread for repeatable, manageable execution.

[[EVIDENCE:c2_models|Figure 2.4. Cross-validation search and the selected classifier settings.]]

Both searches used three group-aware training folds and average precision as the selection measure. AP summarises precision–recall ranking across cut-offs and focuses attention on the minority purchase class. It is not precision at one chosen threshold or a percentage accuracy. The preferred family was selected from training cross-validation before final test inspection. A majority-class dummy supplied a deliberately simple reference.

Keeping the class distribution unchanged was deliberate. Balanced weights change how costly different training errors are to the estimator, not the number of actual purchasers in validation or testing. A model can therefore be trained to pay more attention to purchases while still being assessed against the original imbalance. Precision remains sensitive to that prevalence: even a reasonable ranking can generate many false alerts when purchasers are uncommon. Reporting recall without the corresponding precision would hide the practical workload imposed on a team reviewing those alerts (scikit-learn developers, n.d.-d).

Logistic regression selected C of 0.1 without class weighting and mean cross-validation AP of 0.332. Random forest selected balanced weights, unrestricted depth and minimum leaf size eight, achieving 0.385. I therefore selected the forest for the declared ranking objective. Its mean fitted-training AP was approximately 0.711, substantially above cross-validation performance. This warns that training fit is optimistic and makes the held-out comparison essential.

I next chose decision thresholds using validation F1, testing 0.05–0.80. This treats precision and recall as equally important because no error costs were supplied. Logistic regression selected 0.21 and random forest 0.59. These are development choices, not universal cut-offs or proof of particular true purchase probabilities. I did not refit on validation after choosing thresholds, avoiding an additional change to the score distribution before testing.

## Results analysis and discussion
[[TABLE:classification_metrics|Table 2.1. Final test performance at validation-selected thresholds.]]

At the selected thresholds, logistic regression had precision 0.293, recall 0.581 and F1 0.389. Random forest had precision 0.350, recall 0.469 and F1 0.401. The forest's AP of 0.355 and ROC AUC of 0.770 exceeded the regression values of 0.326 and 0.747. These indicate somewhat better ranking, but neither model delivers a highly reliable list of purchasers: most forest alerts are still non-purchasing sessions.

[[FIG:outputs/classification/04_test_confusion_matrices.png|Figure 2.5. Final test errors for the fixed validation-selected thresholds.]]

The confusion matrices make the trade-off concrete. Logistic regression identifies 222 purchasers, misses 160 and falsely flags 536 non-purchasers. Random forest identifies 179 purchasers, misses 203 and falsely flags 332 non-purchasers. The latter creates fewer false alerts but misses more purchasers. Which is preferable depends on the cost and purpose of intervention. Predicting purchase is not equivalent to identifying people who would benefit from a discount; some flagged customers may buy without assistance.

[[EVIDENCE:c2_test|Figure 2.6. Executed test metrics, including the majority reference and both threshold rules.]]

The always-no-purchase reference has test accuracy 84.5%, higher than the forest's 78.3%, but zero purchase recall and F1. This demonstrates the danger of selecting on accuracy alone. Balanced accuracy, reported alongside class-specific measures, gives each class equal importance. The preferred threshold also illustrates development uncertainty: forest test F1 was 0.411 at 0.5, slightly above 0.401 at the validation-selected 0.59. I retained the preselected cut-off rather than choose a better-looking value after testing. Validation optimisation does not guarantee improvement on another sample.

[[FIG:outputs/classification/06_test_calibration.png|Figure 2.7. Calibration distinguishes ranking quality from probability reliability.]]

Probability reliability gives a different comparison. Logistic regression's Brier score was 0.118, compared with the forest's 0.184; lower is preferred. The forest was also worse on this measure than the always-no-purchase reference, 0.155. Its calibration curve lies below the diagonal, indicating overestimated purchase rates within the displayed bins. Balanced class weights can affect score interpretation, so I would not treat these outputs as dependable purchase probabilities without further calibration work on development data. Selecting the forest for AP does not make it best for every objective.

Approximate group-bootstrap test ranges for the fixed forest were 0.312–0.396 for AP and 0.357–0.444 for F1. Resampling feature groups preserves repeated patterns together. These ranges capture finite test-sample variation, not future website drift or uncertainty from every possible training sample. A chronological or external-site evaluation would offer stronger evidence of operational reliability.

The PageValues sensitivity check was deliberately confined to validation. Adding it increased regression AP from 0.350 to 0.704 and forest AP from 0.367 to 0.719 using otherwise selected settings. This large change shows that the feature is informative, but not that its measurement timing is safe. I kept it outside the main analysis and did not select a replacement model from this result. The comparison distinguishes a tempting performance improvement from a justified deployment claim.

Validation permutation importance identified Month, ProductRelated_Duration and ExitRates as the largest AP dependencies. These are associations used by the fitted model, not effects that a business can directly manipulate to cause purchases. Correlated inputs can substitute for one another, making individual importance incomplete. Reliance on month also raises a practical question about seasonal change, strengthening the case for later-period testing.

Visitor error checks revealed unequal operating characteristics. For new visitors, validation recall was 70.6% with a 36.1% false-positive rate; returning visitors had 43.5% recall and an 11.9% false-positive rate. The Other category contained only 21 sessions. These are descriptive comparisons, not a full fairness audit, but they show why one aggregate score can hide different burdens. I would investigate consequences before using alerts to allocate assistance.

## Conclusions
The forest gives the strongest ranking among the tested main models, while logistic regression gives better probability reliability in this run. The research question is therefore answered through a trade-off rather than a single universally superior classifier. Excluding PageValues and protecting separate splits makes the experiment more defensible, but does not establish real-time availability or future-period performance. Significant false alerts and missed purchasers remain.

My first recommendation is an input-availability audit that specifies exactly when a decision would be made and which measures are known then. Second, I would collect later-period evaluation data and reconsider calibration and thresholds using development data and explicit intervention costs. Third, I would run a small randomised assistance trial, comparing additional purchases, margin, service burden and opt-outs with a control. Error rates should be reviewed across relevant groups. The notebook supports these next experiments; it does not demonstrate that predictive targeting has already increased sales.

The business objective would determine the next model choice. If a team mainly needs to order sessions for limited manual review, ranking may matter most. If it needs an estimated purchase rate for planning, the calibration weakness becomes more serious. If missed purchasers are particularly costly, the higher-recall operating point may be preferable despite more alerts. I would agree these consequences before selecting another threshold, rather than describe one metric as a complete definition of success. This keeps the analytical recommendation tied to a concrete decision and prevents test-set optimisation after the fact.

## References
Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324

Sakar, C., & Kastro, Y. (2018). Online shoppers purchasing intention dataset [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. Neural Computing and Applications, 31(10), 6893–6908. https://doi.org/10.1007/s00521-018-3523-0

scikit-learn developers. (n.d.-b). Common pitfalls and recommended practices. https://scikit-learn.org/stable/common_pitfalls.html

scikit-learn developers. (n.d.-d). Metrics and scoring: Quantifying the quality of predictions. https://scikit-learn.org/stable/modules/model_evaluation.html

# Task 3 Text mining
## Title
Identifying review sentiment across product film and restaurant sentences

## Introduction
Review text can reveal attitudes that structured counts alone cannot explain. However, manually reading every sentence becomes demanding as feedback grows. My aim was to assess a transparent supervised sentiment approach, rather than assume that a word cloud can identify satisfaction reliably. The research question was: how well can TF-IDF with logistic regression distinguish positive from negative sentences across Amazon, IMDb and Yelp, and what limitations appear across those domains?

The dataset accompanies research on learning individual labels from grouped information (Kotzias et al., 2015). My experiment uses its supplied sentence labels with a conventional sparse-text model, not the original paper's deep-feature approach. TF-IDF converts observed language into weighted numerical features, while logistic regression learns associations between those features and sentiment. I also examined domain differences and mistakes, linking any business recommendation to observed limitations rather than claiming human-like understanding of reviews.

## Datasets
I used UCI Sentiment Labelled Sentences: 3,000 sentences, with 1,000 from each domain. Each source deliberately contains 500 positive and 500 negative examples, selected to avoid neutral sentiment (Kotzias, 2015). These labels permit direct evaluation instead of treating the model's own output as evidence of correctness. However, the selected balance does not estimate actual satisfaction rates, and performance on mixed or neutral feedback is unknown.

[[EVIDENCE:c3_data|Figure 3.1. Executed parsing and source checks preserving all 3,000 labelled sentences.]]

The collection cell downloads the archive into data/text_mining and validates the three text files. Two IMDb records span physical line breaks, producing 1,002 lines but 1,000 labelled sentences. I joined their continuation text rather than lose records through quotation-sensitive CSV parsing. Original bytes remain unchanged. The cleaned data contains 22 repeated text occurrences after their first instance, no conflicting cleaned-text label groups and no empty sentences.

Public review excerpts still require responsible handling. I used aggregate analysis and limited local examples rather than infer personal traits or identify reviewers. Dialect, sarcasm and cultural context can affect errors, while a binary label oversimplifies mixed opinion. No conclusion here establishes a specific business's current reputation or justifies automatically suppressing criticism. A representative local sample and wider label scheme would be needed for operational decisions.

## EDA and data preprocessing
I retained raw text and produced a cleaned copy using fixed rules. Cleaning standardised character forms, lowercase and spacing, removed HTML tags and expanded negative contractions. For example, retaining the distinction between good and not good matters more than aggressively removing short words. I did not stem or lemmatise, and kept stop words in model inputs. These choices preserve readable terms and avoid additional assumptions, while leaving some spelling and contextual variation unresolved.

I reserved 600 sentences for final testing and used 2,400 for training. Stratified group splitting preserved domain and label balance while keeping identical cleaned sentences together. Each domain contributed 400 positive and 400 negative training examples, plus 100 of each label for testing. Fixed cleaning can occur before this split because it learns no corpus statistics; vocabulary and TF-IDF weights were learned only within training. Original review IDs are unavailable, so protection against matching text does not guarantee separation of every near-duplicate or excerpt from a shared review.

[[EVIDENCE:c3_prepare|Figure 3.2. Cleaned-text preparation and the executed group-separated split counts.]]

Training EDA showed median lengths of nine words for Amazon, twelve for IMDb and ten for Yelp. The overall median was ten and the maximum 71. The length distributions overlap across sentiments, so length alone does not clearly distinguish positive from negative. Longer sentences can contain mixed statements; shorter ones may lack context. I retained them rather than equate unusual length with an error.

[[FIG:outputs/text_mining/02_sentiment_wordclouds.png|Figure 3.3. Training-only word clouds show frequency, not sentiment strength or satisfaction prevalence.]]

For the required word clouds, I removed common display words but retained not, no and nor. This plotting choice did not alter the model inputs. Negative texts frequently included not and bad, while positive texts frequently included great and good. Not occurred in both classes, illustrating the importance of phrases. Domain nouns such as phone, movie and food identify topics rather than sentiment. I saved exact counts because font sizes are separately scaled within clouds and should not be treated as precise cross-cloud comparisons.

## Models
I used a pipeline combining TfidfVectorizer and logistic regression. TF-IDF weights terms using their sentence frequency and distribution across training documents; sublinear term frequency reduces the influence of repeatedly using a word. The representation is sparse because each sentence uses only a small part of the vocabulary (scikit-learn developers, n.d.-e). It retains individual terms and, where selected, adjacent two-word phrases, but cannot model full discourse or reliably understand irony (scikit-learn developers, n.d.-c).

I compared twelve settings: word-only versus word-plus-bigram features, minimum document frequency one versus two, and C values 0.1, one and ten. Vocabulary was capped at 10,000 features and optimisation allowed 2,000 iterations. Three group-aware training folds selected macro F1, giving equal weight to the two sentiments. Oversampling was unnecessary for this deliberately balanced sample. The classification threshold remained 0.5 rather than being adjusted after testing.

[[EVIDENCE:c3_models|Figure 3.4. Executed text-model search and selected representation settings.]]

The selected pipeline used C of ten, minimum document frequency two and individual words plus bigrams. Mean training cross-validation macro F1 was 0.820, and refitting on all training sentences produced 4,531 terms. This is a development score rather than 82% accuracy or a final test result. A majority-label dummy provided a reference that ignores sentence content. Comparing against it establishes whether learning words contributes beyond always selecting one label.

## Results analysis and discussion
[[TABLE:sentiment_metrics|Table 3.1. Sentiment test results overall and across domains.]]

The held-out model achieved 80.5% accuracy and macro F1 of 0.805, compared with 50% accuracy and macro F1 of 0.333 for the reference. It correctly classified 483 of 600 sentences. Positive precision was 0.812 and recall 0.793. Macro F1 keeps both sentiments visible, while the confusion matrix reveals the errors hidden by one headline score.

[[FIG:outputs/text_mining/03_test_results.png|Figure 3.5. Sentiment confusion matrix and domain-level macro F1 on the held-out sample.]]

There were 245 correct negative and 238 correct positive predictions. Fifty-five negatives were labelled positive, potentially overlooking criticism, while 62 positives were labelled negative. Approximate group-bootstrap macro F1 ranged from 0.779 to 0.834. This describes variation in the fixed model's test sample, not uncertainty about every future language setting. Amazon macro F1 was 0.840, IMDb 0.770 and Yelp 0.805, each based on 200 sentences. These differences deserve investigation, but do not establish a universal domain ranking or a causal explanation.

[[EVIDENCE:c3_test|Figure 3.6. Executed sentiment report and domain-specific evaluation.]]

I also ran an exploratory transfer check. Each model learned from the other two domains' training records and predicted the target domain's existing test sentences, excluding matching text. Fixed settings of C one, word-plus-bigram features and minimum frequency one avoided tuning on target outcomes. Macro F1 fell to 0.780 for Amazon, 0.681 for IMDb and 0.710 for Yelp. This suggests that general sentiment language transfers incompletely. However, transfer training also used fewer sentences and different fixed settings, so the drop cannot be attributed to domain shift alone. The reused test set makes this an additional comparison, not independent replication.

[[FIG:outputs/text_mining/04_domain_transfer.png|Figure 3.7. Exploratory transfer results, qualified by different training sizes and settings.]]

Learned negative-associated terms included not, bad, poor and worst; positive-associated terms included great, good, nice and love. These coefficients describe model associations, unlike word-cloud frequency. They do not establish that a term always carries one sentiment. Inspecting the 117 mistakes also revealed incorrect predictions far from 0.5, so score strength cannot be treated as trustworthy confidence. The inspection was descriptive and did not trigger post-test retuning.

## Conclusions
TF-IDF with logistic regression provides a useful benchmark for these clearly polar sentences and outperforms the simple reference. Nevertheless, the domain comparison, transfer results and errors show why deployment needs local evidence. The experiment cannot measure natural satisfaction prevalence, identify neutral opinion or establish which intervention would improve a business.

I would first label representative local feedback, explicitly including neutral and mixed cases, then assess later-period performance and errors across relevant language varieties. A human-assisted review pilot could measure time saved, missed complaints, reviewer corrections and agreement. Uncertain or consequential cases should remain with human reviewers. Word patterns can guide further investigation, but a frequent complaint-related term alone is insufficient evidence for a product change. These steps connect the analytical result to a testable use while preserving its limits.

I would also separate sentence-level performance from a claim about a complete review. One review may praise a product's appearance while criticising its reliability, and its individual sentences may express different attitudes. Combining those predictions into one overall judgement requires an additional aggregation rule and evaluation, neither of which is established here. A useful pilot would retain the original text and allow a reviewer to correct the suggested label, making it possible to measure where the tool saves effort and where it introduces work. That is a more defensible use of this benchmark than presenting its score as automated understanding of every customer.

## References
Kotzias, D. (2015). Sentiment labelled sentences [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C57604

Kotzias, D., Denil, M., de Freitas, N., & Smyth, P. (2015). From group to individual labels using deep features. In Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 597–606). https://doi.org/10.1145/2783258.2783380

scikit-learn developers. (n.d.-c). Feature extraction. https://scikit-learn.org/stable/modules/feature_extraction.html

scikit-learn developers. (n.d.-e). TfidfVectorizer. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
