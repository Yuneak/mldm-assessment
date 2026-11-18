"""Apply plain-language explanations without changing notebook code or outputs."""
from pathlib import Path
import copy
import re
import nbformat

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / '01_clustering.ipynb'
nb = nbformat.read(path, as_version=4)
original_code = [copy.deepcopy(c) for c in nb.cells if c.cell_type == 'code']
original_headings = [line for c in nb.cells if c.cell_type == 'markdown'
                     for line in c.source.splitlines() if re.match(r'^#{1,6} ', line)]

intro = '''# Customer segmentation using purchasing behaviour
## Task 1 — Clustering analysis

**Research question:** What customer segments can be identified from purchasing behaviour, how consistently do two clustering approaches recover them, and how could the results inform marketing decisions?

My aim is to find groups of customers with similar purchasing behaviour. I compare K-means and Ward hierarchical clustering, then examine what the groups have in common and how they differ. I also check whether the results change when I use different samples or preparation choices.

There are no known correct customer segments in this dataset. I therefore assess how well the groups are separated, how consistent they are, and whether their profiles could help a business make decisions. The groups describe recorded behaviour; they do not measure customers' personalities.'''

before = [
'''I first prepare the tools and file locations needed for the analysis. I use the same project environment as the other tasks so that the notebooks share the same libraries.

I set the random seed to 42 to make random choices repeatable. I also limit supported numerical calculations to one thread to avoid unnecessary overhead for this small dataset. The original dataset stays unchanged, while figures and results are saved in `outputs/clustering/`.''',
'''I use the Customer Personality Analysis dataset from [Akash Patel's Kaggle page](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis). Each row is a customer record. The columns describe household details, spending across six product categories, purchases through different channels, and campaign responses. The publisher credits Dr Omar Romero-Hernandez for the data.

This dataset suits clustering because customers may share purchasing patterns even though no segment labels are provided. My first step is to load the file and check its size, missing values, repeated records and numerical summaries. I also record a file fingerprint so that I can identify the exact source file used.

The available description does not fully establish the sampling process, currency or date when all measurements were collected. I cannot assume that these customers represent the wider population. I exclude customer IDs from clustering and use personal details only to describe the groups afterwards. Even behaviour-based groups may reflect social inequalities, so they should not automatically determine who receives good service or access to offers. Public access to the data also does not establish customer consent for every possible use.''',
'''I now examine the distributions and relationships in the data before deciding how to prepare it. I calculate total spending and summed purchases so that I can describe overall purchasing activity. I also check unusual values and whether any columns contain the same value for everyone.

I keep a separate working copy of the data. Income is not a clustering input, so I leave its missing values as missing rather than invent replacements. I retain matching profiles with different IDs because they are not proven to be duplicate people; I test their influence later.

For an approximate age profile, I subtract birth year from 2014, the latest enrolment year. This is a reference-year assumption, not a confirmed observation date. I flag ages outside 18–100 for review and leave them out of age summaries. I do not remove those customers, and age does not affect the clustering.''',
'''My aim here is to prepare six features for comparing customers: total spending, summed purchases, days since the last purchase, monthly website visits, website purchase share and catalogue purchase share.

The channel shares describe the proportion of each customer's recorded channel purchases. I leave out store share because it can be calculated from the other two shares when purchases are recorded. For customers with zero total purchases, I set the undefined shares to zero. This keeps them in the analysis, but zero then does not always mean a genuine channel preference. The purchase totals and shares are useful summaries, although the documentation does not confirm perfectly matching measurement periods.

I use total spending instead of adding all six spending categories as separate inputs. This reduces repeated emphasis on spending, but means that detailed product preferences do not directly form the groups. I leave deal counts for later profiling because some exceed the summed channel counts.

I apply `log1p`, meaning log(1 + value), to spending, purchases and website visits. This compresses large values while allowing zeros. I then standardise all six features so that their numerical scales are comparable. These are modelling choices, so I examine their effects here and test alternatives later.''',
'''I compare two ways of grouping the same customers. K-means repeatedly assigns customers to their nearest group centre and updates the centres. Ward hierarchical clustering starts with individual customers and gradually merges groups with the smallest increase in within-group variation.

I test 2–8 clusters for each method. K-means uses k-means++ starting centres, 30 initialisations, up to 500 iterations and a tolerance of 0.0001. These settings help it find a consistent solution rather than rely on one random start. Ward uses Euclidean distance and does not need random starting centres.

Both methods suit numerical features, but both favour compact groups and depend on how distance is defined. Their agreement would not prove that other clustering methods would find the same structure. Ward also makes merges that it cannot undo and requires more work as the dataset grows.

I choose the cluster count with the highest silhouette score for each method, provided every group contains at least 5% of customers. This is my practical minimum-size rule, not a requirement of clustering. Higher silhouette and Calinski–Harabasz values are preferred, while lower Davies–Bouldin values are preferred. These measures assess separation and spread, not accuracy against known customer types. The elbow plot and hierarchy provide supporting views.''',
'''I now look more closely at the selected two-group solutions. I rename the groups so that segment 0 has lower median spending and segment 1 has higher median spending. This only changes their names; it does not move customers between groups.

I use PCA to show the six-feature data in two dimensions. The clustering still uses all six features; the plot is only a simplified picture. I then compare the methods using Adjusted Rand Index (ARI) and a table of overlapping assignments. An ARI of 1 means identical groupings, while a value near zero means agreement around chance level.

Finally, I inspect each customer's silhouette value. Values near zero suggest an unclear boundary, while negative values suggest that the customer is closer on average to the alternative group. This helps me see what the overall average score hides.''',
'''A useful result should not depend entirely on one random start or one exact customer sample. I first repeat K-means with five seeds. I then repeat each method on five random samples containing 80% of customers, recalculating the scaling within each sample.

I also check three choices: removing website visits, leaving the features unlogged, and retaining only one occurrence of each non-ID profile. I compare each new grouping with the original using ARI, keeping the selected cluster count fixed.

These checks assess consistency, not prediction accuracy on new customers. In the sampling tests I compare only the customers present in both results. I also revisit the earlier two- and three-cluster scores to see whether a more detailed split is supported.''',
'''I now describe the groups using the original values, which are easier to understand than scaled scores. I focus on medians because unusually large values can pull averages upward. I also show group sizes, shares of recorded spending, channel use and campaign responses.

Income, approximate age, household details and response were not inputs to clustering. I use them here to see how the groups differ beyond the features that formed them. Missing income remains excluded from income medians, and the table reports how many values are missing.

The heatmaps compare the groups with the overall average on the prepared features. The bar charts show median product spending in the original units. These are descriptions of the observed customers, not explanations of what caused their behaviour.''',
'''I bring the model comparisons, consistency checks and customer profiles together to answer my research question. My aim is to explain why I prefer one solution and what decisions it could help inform.

I separate observed findings from proposed actions. Differences in spending or campaign response can suggest an experiment, but they do not prove that a particular offer will work. I therefore propose small controlled trials rather than claim that segmentation will automatically increase revenue.''',
'''I finish by saving each customer's segment assignment and a record of the analysis settings. The checks confirm that every source customer has one assignment per method, the expected number of groups is present, and the evaluation scores are finite numbers.

The tables and figures have already been saved during the analysis. The final file list brings these outputs together. The assignment file includes source IDs, so it is an individual-level working file rather than a table for public reporting.'''
]

after = [
'''**What I found:** The notebook is using Python 3.13.7 from the shared `.venv`, with pandas 3.1.1 and scikit-learn 1.9.1. The printed path points to `data/clustering/marketing_campaign.csv`. This confirms the environment and file location before I load the customer records.''',
'''**What I found:** The file contains 2,240 customers and 29 columns. There are 24 missing income values, but no missing values in the behavioural columns used later for clustering. Two columns, `Z_CostContact` and `Z_Revenue`, have only one value each and cannot distinguish customers.

There are no completely duplicated rows or repeated IDs. However, 182 records repeat an earlier profile when ID is ignored. I cannot tell whether these are different people with identical recorded details or repeated records, so I keep them initially and check their influence later.

The numerical summary also shows unusual values, including a maximum income of 666,666 and very early birth years. These need caution, but a large value alone is not proof of an error. The file fingerprint records which version I analysed; it does not establish that the data is correct.''',
'''**What I found:** Enrolment dates run from 30 July 2012 to 29 June 2014. Using 2014 as the age reference flags three ages outside my chosen range. Six customers have zero summed channel purchases, and three have deal counts above their summed channel counts. I retain their records but account for these issues when calculating features.

The spending histogram has many low values and a long tail towards higher values. Median total spending is 396, compared with a mean of about 606. This supports reducing the influence of large spending values before calculating distances. Purchase counts show concentrations at lower and higher activity levels, but that chart alone does not establish how many clusters exist.

Recency is spread fairly evenly across 0–99 days, with a median of 49. Website visits are mainly concentrated around several visits per month, with a median of six. The extreme income stretches that chart's horizontal axis. The age chart describes approximate historical ages, not current ages.

The correlation heatmap shows that spending categories generally rise together. For example, meat spending and catalogue purchases have a correlation of about 0.72. This is an association, not proof of which channel was used for a product. Website visits are negatively related to several spending measures, suggesting that frequent browsing does not necessarily mean more buying. Recency has almost no linear relationship with the other displayed measures. These patterns help explain my feature choices, without establishing causes.''',
'''**What I found:** All 2,240 customers remain, with six numerical features each. The finite-value check passes, so there are no missing or infinite values in the prepared matrix `X`. The scaled feature means are approximately zero, making their numerical scales comparable. A negative scaled value means below average, not a negative purchase or spending amount.

The before-and-after spending charts show how logging compresses the high values. Spending skew changes from 0.861 to −0.371, so its long right tail becomes less pronounced. Logging is not equally helpful for every feature: website-visit skew changes from 0.208 to −1.021, making it more skewed in the opposite direction. I therefore cannot claim that logging improves every distribution or makes the data normal. I retain this version for comparison and later check how much omitting logging changes the groups.''',
'''**What I found:** I fitted 14 solutions: seven cluster counts for each of the two methods. Every candidate passes my minimum-size rule. Both methods achieve their highest silhouette at two clusters, so both selected solutions contain two groups.

At two clusters, K-means has silhouette 0.322, Davies–Bouldin 1.248 and Calinski–Harabasz 1,260.2. Ward has 0.304, 1.290 and 1,134.3 respectively. All three measures favour K-means here, although the silhouette advantage is small and neither score suggests perfectly separated groups.

The comparison charts show weaker silhouette scores as I add more groups within the tested range. K-means inertia falls as the number of centres increases, which is expected and is not enough to justify extra clusters. The dendrogram shows how Ward merges customers into larger groups; its 20 displayed leaves are a shortened view of the hierarchy, not a decision to select 20 clusters.''',
'''**What I found:** PC1 represents 48.6% of variation and PC2 represents 21.6%, giving 70.2% together. The scatter plots therefore preserve much, but not all, of the variation. Dots keep the same positions in both plots because the PCA coordinates are shared; their colours change where the algorithms disagree.

Both plots show a broad lower-spending and higher-spending split, but there is no large empty gap between the groups. Customers near the boundary have less distinct assignments. I therefore see these as useful divisions of a connected customer population rather than two completely separate types of people.

The methods have ARI 0.602. With the spending-ordered labels, they give matching assignments to 1,989 customers and different assignments to 251. The matching proportion is 88.8%, but neither this proportion nor ARI is a prediction-accuracy score.

The silhouette charts show stronger separation for K-means overall. Its average is 0.322, and about 0.31% of customers have negative values. Ward averages 0.304, with about 5.98% negative. Negative values identify customers worth examining more closely; they do not establish objectively wrong assignments.''',
'''**What I found:** K-means gives identical groupings across all five tested seeds, with ARI 1.000 each time. It is also consistent across the 80% customer samples: mean ARI is 0.986, ranging from 0.956 to 1.000. Ward changes more across those samples, with mean ARI 0.747 and a range of 0.611–0.947. This favours K-means for consistency under the changes I tested.

Changing the feature preparation still matters. Removing website visits gives ARI 0.686 for K-means and 0.875 for Ward. Omitting logging, while keeping standardisation, gives 0.735 and 0.436. The original groups therefore depend partly on browsing information and the way large values are handled, especially for Ward without logging.

Keeping one occurrence of each non-ID profile leaves 2,058 records. K-means gives the same assignments for those retained customers, with ARI 1.000, while Ward changes, with ARI 0.741. This does not prove that the removed profiles were errors; it shows their influence on the results.

The final table also favours two over three clusters for both methods on all three internal measures. Overall, K-means is stable under starts and sampling, but that does not make it independent of my feature choices.''',
'''**What I found:** K-means segment 0 contains 1,158 customers, or 51.7% of the sample. Median spending is 71 and median summed purchases are six. Segment 1 contains 1,082 customers, or 48.3%, with median spending 1,067.5 and 19 purchases. Segment 1 accounts for 88.4% of recorded spending, although that is not a measure of profit.

Segment 0 has more monthly website visits at the median: seven compared with four. Its median website purchase share is also higher, 36.4% versus 28.6%, but a higher share does not necessarily mean more website purchases because its total purchases are lower. Segment 1 has a higher catalogue share: 23.8% versus a zero median in segment 0.

Recency is similar at 49 and 51 days, so I do not label either group inactive or at risk of churn. Median income is higher in segment 1, and its approximate median age is 47 rather than 42. These are descriptive differences; age and income did not determine the clustering. Both groups have a median of one child or teenager in the household.

The latest-campaign response rate is 10.0% in segment 0 and 20.1% in segment 1. Response was not used to form the clusters, making this an interesting additional association. It does not prove that targeting segment 1 will double future campaign success.

Ward gives a similar broad pattern, but puts 1,269 customers in the higher-spending group and 971 in the lower-spending group. Their median spending is 968 and 60 respectively. This supports the overall behavioural distinction while showing that its boundary depends on the method.

In the heatmaps, red means above the overall average on a prepared feature and blue means below it. These are standardised group averages, not correlations or currency amounts. The colours highlight spending, purchases, visits and catalogue share, while recency is close to average in both groups.

The product charts show higher median spending in segment 1 across every category, especially wine and meat in absolute spending amounts. This suggests that the segmentation mainly captures purchasing intensity rather than distinct product-specialist groups. Higher spending on a category does not establish stronger preference, because prices and quantities may differ.''',
'',
'''**What I found:** All final checks pass. Each of the 2,240 customers has one label from each method, both methods have two groups, and the evaluation scores are finite. The output list includes nine figures, comparison and profile tables, stability and sensitivity results, customer assignments and an analysis manifest.

The manifest records the source fingerprint, features, transformations, seed, selected cluster counts, software versions and execution time. Together with the saved notebook outputs, this records how I obtained these results. These checks confirm that the outputs are complete in the ways tested; they do not independently prove the business value of the segmentation.'''
]

conclusion = '''### Reading the executed findings

**What I conclude:** I prefer the two-cluster K-means solution because it has slightly better internal evaluation scores and more consistent assignments under customer subsampling. It provides a broad distinction between lower and higher purchasing activity, with additional differences in browsing and catalogue use. It is less convincing as a way to distinguish recent from inactive customers because recency is similar.

The groups suggest different engagement ideas, but they do not identify the best offer. I would compare a proposed message or offer with a randomly assigned control within each segment, measuring additional purchases, margin after costs and opt-outs. This would test whether segmentation actually improves a decision.

More browsing alongside less purchasing suggests a question about the online experience. It does not prove that checkout problems caused the pattern. I would investigate this before choosing an intervention. Likewise, I would need purchases recorded over time before proposing a churn programme.

Before wider use, I would compare these results with later customer data and a simple spending-based rule. The clustering is only worth the extra effort if it supports better decisions than that simpler option. K-means can assign new customers using the same saved preparation and centres; Ward needs a separate assignment approach or reclustering.

My answer to the research question is that the data supports two useful behavioural segments under the chosen features and preparation. The evaluation and consistency checks favour K-means, while the sensitivity results show why I should not treat its labels as permanent facts. The analysis supports further business testing, rather than guaranteed improvements in revenue.'''

new_cells = []
code_index = 0
for cell in nb.cells:
    if cell.cell_type == 'markdown':
        if cell.source.startswith('**What I found:**') and cell.metadata.get('mldm_role') != 'collection_result':
            continue  # Replace this script's earlier result notes on repeat runs.
        headings = [line for line in cell.source.splitlines() if re.match(r'^#{1,6} ', line)]
        if cell.source.startswith('# Customer segmentation'):
            cell.source = intro
        elif headings and re.match(r'^## \d+\.', headings[0]):
            number = int(re.match(r'^## (\d+)\.', headings[0]).group(1))
            cell.source = headings[0] + '\n\n' + before[number - 1]
        elif headings and headings[0] == '### Reading the executed findings':
            cell.source = conclusion
        elif headings and headings[0] == '## References and further reading':
            # Preserve the source list while removing reader-facing instructions.
            lines = cell.source.splitlines()
            links = [line for line in lines if line.startswith('- ')]
            cell.source = headings[0] + '\n\n' + '\n'.join(links) + '''

I used the dataset description to understand the customer measures and the scikit-learn documentation to explain the methods and evaluation scores. The conclusions above come from the file and outputs analysed in this notebook. The dataset is listed as published in 2021, while the documentation pages do not state a publication date in these references.'''
        new_cells.append(cell)
    else:
        new_cells.append(cell)
        if cell.metadata.get('mldm_role') == 'dataset_collection':
            continue
        if after[code_index]:
            new_cells.append(nbformat.v4.new_markdown_cell(after[code_index]))
        code_index += 1

nb.cells = new_cells
assert [c for c in nb.cells if c.cell_type == 'code'] == original_code, 'Code or outputs changed.'
new_headings = [line for c in nb.cells if c.cell_type == 'markdown'
                for line in c.source.splitlines() if re.match(r'^#{1,6} ', line)]
assert new_headings == original_headings, 'Original headings changed.'
nbformat.validate(nb)
nbformat.write(nb, path)
print(f'Rewrote explanations for {code_index} code cells; headings, code and outputs preserved.')
