# Results

All tables and figures for **NLC²: A Lexical and Semantic Predicate Refinement Pipeline for Visual Genome**.

The pipeline has four steps: normalization (**N**), lemmatization (**L**), clustering (**CL**) and canonicalization (**CA**). The proposed method, **NLC²**, is N+L+CL+CA; its folder is `VG150_LEMMA_CLUSTER_POS`. It is shown in bold in the tables.

## Main findings

- **Smaller vocabulary.** NLC² reduces unique predicates by about 64.7% and malformed predicates by about 70.9%.
- **More usable annotations.** Its VG150 subset keeps 5.7% more relationships on VG 1.2 and 5.5% more on VG 1.4 than the baseline.
- **Better scores on each variant's own test set.** NLC² raises F1@100 by 0.614 pp (SGDet) and 0.892 pp (PredCls) on VG 1.2, and by 0.794 pp and 2.390 pp on VG 1.4. The largest gains come from N+CL. Vocabularies differ between variants, so these scores are not directly comparable.
- **Lower scores on the shared test set.** On the predicates common to all variants, NLC² and most other variants score below the baseline. Most of the loss comes from `of` and `at`.

## Contents

- [Visual Genome analysis](#visual-genome-analysis): Tables 1–2, Figure 1
- [Pipeline](#pipeline): Figure 2
- [Generated datasets](#generated-datasets): Tables 3–6
- [Training setup and clustering threshold](#training-setup-and-clustering-threshold): Tables 7–8
- [Independent evaluation](#independent-evaluation): Table 9, Figures 3–4
- [Shared evaluation](#shared-evaluation): Table 10, Figures 5–7
- [Other datasets](#other-datasets): Table 11
- [How to reproduce](#how-to-reproduce)

## Visual Genome analysis

**Table 1.** Predicate annotation statistics of VG 1.2 and 1.4.

| Visual Genome 1.2 & 1.4 | Value |
|---|---:|
| Total Images | 108,077 |
| Total Relationships | 2,316,104 |
| Unique Predicates | 33,122 |
| Predicates occurring < 10 times | 30,425 (92.3%) |

**Table 2.** Predicates with annotation mistakes in VG 1.2 and 1.4.

| Mistake type | VG 1.2 | VG 1.4 |
|---|---:|---:|
| Malformed predicates | 20,140 | 20,147 |
| with entity (noun) | 13,808 | 13,821 |
| with attribute (adj.) | 5,691 | 5,678 |
| Full sentences & errors | 7,131 | 7,136 |

**Figure 1.** Predicate composition of VG 1.2 / 1.4. Three structural groups cover 93.22% / 93.23% of the 33,122 predicates; 6.78% / 6.77% remain unclassified.

![Share of verb, positional and combined predicates in Visual Genome 1.2 and 1.4](figures/fig1_predicate_types.png)

## Pipeline

**Figure 2.** The four-step refinement pipeline.

![The four steps of the NLC² pipeline](figures/fig2_pipeline.png)

## Generated datasets

**Table 3.** Full-vocabulary statistics of the datasets generated from VG 1.2.

| Metric | VG | N | N+CL | N+L | N+CA | N+L+CA | N+L+CA+CL | N+L+CL | **NLC²** | N+L+CL+CA+CL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Dataset size and relationships* |  |  |  |  |  |  |  |  |  |  |
| Relationships | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | **2,316,104** | 2,316,104 |
| Unique Predicates | 33,122 | 32,969 | 29,172 | 29,637 | 17,733 | 12,361 | 11,645 | 27,128 | **11,637** | 11,389 |
| *Predicate frequency and coverage* |  |  |  |  |  |  |  |  |  |  |
| Mean Predicate Frequency | 69.926 | 70.251 | 79.395 | 78.149 | 130.610 | 187.372 | 198.893 | 85.377 | **199.029** | 203.363 |
| Average Words per Predicate | 2.5116 | 2.5138 | 2.5267 | 2.5865 | 2.0557 | 2.0912 | 2.0897 | 2.5877 | **2.0891** | 2.0884 |
| *Predicate type breakdown* |  |  |  |  |  |  |  |  |  |  |
| Number of Verbs | 6,441 | 6,406 | 6,077 | 4,153 | 6,017 | 3,590 | 3,511 | 4,052 | **3,476** | 3,452 |
| Number of Positionals | 921 | 921 | 893 | 871 | 483 | 466 | 460 | 856 | **462** | 460 |
| Verb Only | 9,614 | 9,594 | 8,376 | 7,870 | 6,049 | 4,841 | 4,591 | 7,189 | **4,557** | 4,477 |
| Positional Only | 7,834 | 7,778 | 7,183 | 8,245 | 1,433 | 1,528 | 1,441 | 7,653 | **1,460** | 1,429 |
| Verb + Positional | 13,428 | 13,361 | 11,537 | 11,119 | 8,138 | 3,735 | 3,516 | 10,044 | **3,513** | 3,423 |
| Unclassified | 2,246 | 2,236 | 2,076 | 2,403 | 2,113 | 2,257 | 2,097 | 2,242 | **2,107** | 2,060 |
| *Error diagnostics* |  |  |  |  |  |  |  |  |  |  |
| Malformed Predicates | 20,140 | 20,099 | 18,106 | 19,848 | 6,080 | 6,257 | 5,835 | 18,222 | **5,838** | 5,705 |
| with Noun | 13,808 | 13,774 | 12,528 | 14,077 | 3,427 | 3,821 | 3,552 | 12,989 | **3,584** | 3,498 |
| with Attribute | 5,691 | 5,682 | 5,085 | 5,623 | 1,636 | 1,698 | 1,572 | 5,105 | **1,573** | 1,536 |
| Full sentences & errors | 7,131 | 7,132 | 6,337 | 6,869 | 2,268 | 2,204 | 2,072 | 6,260 | **2,050** | 2,013 |

**Table 4.** Full-vocabulary statistics of the datasets generated from VG 1.4.

| Metric | VG | N | N+CL | N+L | N+CA | N+L+CA | N+L+CA+CL | N+L+CL | **NLC²** | N+L+CL+CA+CL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Dataset size and relationships* |  |  |  |  |  |  |  |  |  |  |
| Relationships | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | 2,316,104 | **2,316,104** | 2,316,104 |
| Unique Predicates | 33,122 | 32,969 | 29,231 | 29,644 | 17,703 | 12,413 | 11,686 | 27,141 | **11,688** | 11,427 |
| *Predicate frequency and coverage* |  |  |  |  |  |  |  |  |  |  |
| Mean Predicate Frequency | 69.926 | 70.251 | 79.235 | 78.131 | 130.831 | 186.587 | 198.195 | 85.336 | **198.161** | 202.687 |
| Average Words per Predicate | 2.5116 | 2.5138 | 2.5257 | 2.5861 | 2.0555 | 2.0902 | 2.0899 | 2.5873 | **2.0868** | 2.0872 |
| *Predicate type breakdown* |  |  |  |  |  |  |  |  |  |  |
| Number of Verbs | 6,438 | 6,404 | 6,096 | 4,160 | 6,015 | 3,576 | 3,490 | 4,038 | **3,460** | 3,432 |
| Number of Positionals | 921 | 921 | 895 | 871 | 483 | 466 | 460 | 854 | **462** | 458 |
| Verb Only | 9,616 | 9,593 | 8,418 | 7,874 | 6,039 | 4,855 | 4,590 | 7,202 | **4,574** | 4,486 |
| Positional Only | 7,842 | 7,783 | 7,197 | 8,244 | 1,433 | 1,529 | 1,452 | 7,667 | **1,465** | 1,425 |
| Verb + Positional | 13,420 | 13,356 | 11,536 | 11,122 | 8,113 | 3,770 | 3,542 | 10,031 | **3,540** | 3,450 |
| Unclassified | 2,244 | 2,237 | 2,080 | 2,404 | 2,118 | 2,259 | 2,102 | 2,241 | **2,109** | 2,066 |
| *Error diagnostics* |  |  |  |  |  |  |  |  |  |  |
| Malformed Predicates | 20,147 | 20,103 | 18,138 | 19,842 | 6,081 | 6,272 | 5,848 | 18,243 | **5,868** | 5,729 |
| with Noun | 13,821 | 13,791 | 12,553 | 14,083 | 3,440 | 3,845 | 3,595 | 13,002 | **3,610** | 3,525 |
| with Attribute | 5,678 | 5,665 | 5,098 | 5,613 | 1,627 | 1,686 | 1,566 | 5,110 | **1,569** | 1,529 |
| Full sentences & errors | 7,136 | 7,134 | 6,355 | 6,874 | 2,270 | 2,217 | 2,068 | 6,271 | **2,070** | 2,030 |

**Table 5.** Changes to the VG150 top-50 predicate vocabulary. *Changed-Form Predicates* are renamed but map directly to one original predicate. *Merged Predicates* combine several original predicates, and *Baseline Predicates Merged* counts those originals. *New Predicates* have no corresponding form in the original vocabulary.

| Metric | N | N+CL | N+L | N+CA | N+L+CA | N+L+CA+CL | N+L+CL | **NLC²** | N+L+CL+CA+CL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Visual Genome 1.2* |  |  |  |  |  |  |  |  |  |
| Predicates different from Baseline | 0 | 6 | 29 | 5 | 36 | 36 | 29 | **36** | 36 |
| Unchanged Predicates | 50 | 44 | 21 | 45 | 14 | 14 | 21 | **14** | 14 |
| Merged Predicates | 0 | 2 | 1 | 2 | 6 | 6 | 2 | **7** | 7 |
| Baseline Predicates Merged | 0 | 4 | 2 | 4 | 16 | 16 | 4 | **18** | 18 |
| Changed-Form Predicates | 0 | 0 | 27 | 1 | 20 | 20 | 24 | **18** | 18 |
| New Predicates | 0 | 4 | 1 | 2 | 10 | 10 | 3 | **11** | 11 |
| Relationship Change vs Baseline | 94 | 8,054 | 3,867 | 12,149 | 35,314 | 37,447 | 9,478 | **37,832** | 38,033 |
| *Visual Genome 1.4* |  |  |  |  |  |  |  |  |  |
| Predicates different from Baseline | 0 | 5 | 29 | 5 | 36 | 36 | 29 | **36** | 36 |
| Unchanged Predicates | 50 | 45 | 21 | 45 | 14 | 14 | 21 | **14** | 14 |
| Merged Predicates | 0 | 2 | 1 | 2 | 6 | 6 | 2 | **7** | 7 |
| Baseline Predicates Merged | 0 | 4 | 2 | 4 | 16 | 16 | 4 | **18** | 18 |
| Changed-Form Predicates | 0 | 0 | 27 | 1 | 20 | 20 | 24 | **18** | 18 |
| New Predicates | 0 | 3 | 1 | 2 | 10 | 10 | 3 | **11** | 11 |
| Relationship Change vs Baseline | 381 | 7,747 | 3,742 | 11,248 | 30,614 | 32,308 | 8,301 | **32,426** | 33,475 |

**Table 6.** VG150 relationship coverage and predicate-frequency imbalance. Top-10 coverage is a fraction. Head predicates have more than 10K relationships, tail predicates fewer than 5K.

| Metric | VG150 | N | N+CL | N+L | N+CA | N+L+CA | N+L+CA+CL | N+L+CL | **NLC²** | N+L+CL+CA+CL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Visual Genome 1.2* |  |  |  |  |  |  |  |  |  |  |
| Fully-Filtered Relationships | 661,452 | 661,546 | 669,506 | 665,319 | 673,601 | 696,766 | 698,899 | 670,930 | **699,284** | 699,485 |
| Mean Relationships per Image | 7.289 | 7.290 | 7.361 | 7.327 | 7.393 | 7.608 | 7.627 | 7.376 | **7.631** | 7.632 |
| *Long-tail balance* |  |  |  |  |  |  |  |  |  |  |
| Top-10 Predicate Coverage | 0.888 | 0.888 | 0.891 | 0.895 | 0.885 | 0.892 | 0.890 | 0.889 | **0.889** | 0.888 |
| Zipf Exponent | 2.046 | 2.045 | 2.010 | 2.034 | 2.035 | 1.906 | 1.892 | 2.001 | **1.907** | 1.897 |
| Head/Tail Ratio | 15.104 | 15.104 | 13.580 | 14.306 | 15.015 | 14.092 | 13.986 | 13.323 | **13.630** | 13.580 |
| *Visual Genome 1.4* |  |  |  |  |  |  |  |  |  |  |
| Fully-Filtered Relationships | 592,416 | 592,797 | 600,163 | 596,158 | 603,664 | 623,030 | 624,724 | 600,717 | **624,842** | 625,891 |
| Mean Relationships per Image | 6.787 | 6.791 | 6.859 | 6.823 | 6.883 | 7.063 | 7.079 | 6.863 | **7.08** | 7.089 |
| *Long-tail balance* |  |  |  |  |  |  |  |  |  |  |
| Top-10 Predicate Coverage | 0.887 | 0.887 | 0.889 | 0.894 | 0.883 | 0.892 | 0.892 | 0.888 | **0.889** | 0.887 |
| Zipf Exponent | 2.093 | 2.090 | 2.057 | 2.081 | 2.076 | 1.955 | 1.932 | 2.051 | **1.943** | 1.929 |
| Head/Tail Ratio | 15.105 | 15.104 | 13.615 | 14.318 | 14.962 | 14.444 | 14.310 | 13.374 | **13.783** | 13.647 |

## Training setup and clustering threshold

All models are REACT++ with a frozen, pretrained YOLOv8m detector.

**Table 7.** Training configuration.

| Parameter | Value |
|---|---:|
| Base learning rate | 2.0×10⁻⁴ |
| Minimum learning rate | 5.0×10⁻⁷ |
| Weight decay | 0.05 |
| Epochs | 20 |
| Warmup epochs | 2 |
| Batch size | 16 |
| Accumulation steps | 2 |
| Effective batch size | 32 |
| Logit adjustment τ | 0.5 |
| Seeds | 0–4 |

**Table 8.** Sensitivity to the clustering threshold τ under independent evaluation: mean ± standard deviation over five seeds, for N+CL on VG 1.4. These runs are separate from those in Table 9. The bold row is the selected threshold, τ = 0.25: it has the highest unrounded R@100 and F1@100 in both tasks, but not always the highest mR@100.

| Threshold τ | SGDet R@100 | SGDet mR@100 | SGDet F1@100 | PredCls R@100 | PredCls mR@100 | PredCls F1@100 |
|---|---:|---:|---:|---:|---:|---:|
| 0.05 | 33.7±0.3 | 18.1±0.2 | 23.5±0.1 | 59.5±0.5 | 34.9±0.4 | 44.0±0.2 |
| 0.10 | 33.9±0.3 | 18.1±0.3 | 23.6±0.2 | 59.8±0.5 | 34.3±0.3 | 43.6±0.2 |
| 0.15 | 33.4±0.4 | 19.0±0.5 | 24.2±0.3 | 58.9±0.7 | 36.1±1.1 | 44.7±0.6 |
| 0.20 | 33.7±0.3 | 18.5±0.3 | 23.9±0.1 | 59.5±0.6 | 35.1±0.6 | 44.2±0.3 |
| **0.25** | **33.9±0.1** | **18.9±0.1** | **24.3±0.1** | **59.9±0.2** | **36.1±0.2** | **45.1±0.2** |
| 0.30 | 33.1±0.1 | 18.9±0.2 | 24.1±0.1 | 58.3±0.3 | 35.9±0.0 | 44.5±0.1 |
| 0.35 | 33.0±0.5 | 19.1±0.1 | 24.2±0.2 | 58.1±1.0 | 36.1±0.2 | 44.6±0.4 |

## Independent evaluation

Each variant is tested on its own test set. Vocabularies and test relationships differ between variants, so a higher score does not necessarily mean a better dataset.

**Figure 3.** Mean changes in R@100, mR@100 and F1@100 (pp) from the VG150 baseline of the same version, with standard deviations.

![Independent evaluation: changes from the baseline](figures/fig3_independent_evaluation.png)

**Table 9.** Absolute scores, mean ± standard deviation over five seeds.

| Dataset | SGDet R@100 | SGDet mR@100 | SGDet F1@100 | PredCls R@100 | PredCls mR@100 | PredCls F1@100 |
|---|---:|---:|---:|---:|---:|---:|
| *Visual Genome 1.2* |  |  |  |  |  |  |
| VG150 1.2 | 28.4±2.0 | 17.1±0.2 | 21.4±0.6 | 54.2±3.5 | 33.1±0.2 | 41.1±1.0 |
| N | 27.7±1.6 | 17.3±0.1 | 21.3±0.5 | 52.7±2.8 | 33.4±0.3 | 40.9±0.9 |
| N+CL | 30.0±0.9 | 17.7±0.3 | 22.2±0.2 | 57.3±1.6 | 34.5±0.4 | 43.0±0.3 |
| N+L | 29.5±0.9 | 17.5±0.3 | 22.0±0.2 | 56.2±1.7 | 33.8±0.5 | 42.2±0.5 |
| N+CA | 26.5±2.0 | 16.9±0.2 | 20.6±0.5 | 50.8±3.4 | 32.6±0.6 | 39.7±1.0 |
| N+L+CA | 29.3±0.5 | 17.6±0.3 | 22.0±0.2 | 55.8±1.0 | 34.0±0.3 | 42.3±0.4 |
| N+L+CA+CL | 29.6±0.8 | 16.8±0.3 | 21.5±0.2 | 56.2±1.6 | 32.9±0.5 | 41.5±0.1 |
| N+L+CL | 29.2±0.9 | 17.2±0.2 | 21.7±0.2 | 55.3±1.7 | 33.4±0.7 | 41.6±0.4 |
| **NLC²** | **30.0±1.0** | **17.3±0.2** | **22.0±0.2** | **56.8±1.8** | **33.3±0.3** | **42.0±0.3** |
| N+L+CL+CA+CL | 29.4±0.7 | 17.2±0.3 | 21.7±0.2 | 55.7±1.4 | 34.1±0.3 | 42.3±0.4 |
| *Visual Genome 1.4* |  |  |  |  |  |  |
| VG150 1.4 | 30.7±1.5 | 18.0±0.4 | 22.7±0.7 | 54.1±2.6 | 33.9±0.5 | 41.6±1.1 |
| N | 31.5±1.6 | 17.9±0.4 | 22.8±0.5 | 55.5±2.9 | 33.6±0.4 | 41.8±0.8 |
| N+CL | 33.6±0.6 | 18.9±0.2 | 24.2±0.1 | 59.2±1.0 | 35.8±0.6 | 44.6±0.3 |
| N+L | 33.0±0.8 | 18.2±0.3 | 23.5±0.3 | 58.3±1.3 | 34.3±0.5 | 43.2±0.6 |
| N+CA | 30.2±2.0 | 17.7±0.4 | 22.3±0.5 | 53.6±3.1 | 33.2±0.8 | 40.9±0.5 |
| N+L+CA | 30.4±0.5 | 18.5±0.2 | 23.0±0.3 | 54.0±0.7 | 35.2±0.6 | 42.6±0.5 |
| N+L+CA+CL | 32.2±0.7 | 16.2±0.2 | 21.6±0.1 | 56.8±1.0 | 31.2±0.4 | 40.2±0.2 |
| N+L+CL | 32.8±0.9 | 18.5±0.1 | 23.6±0.2 | 57.8±1.3 | 35.1±0.4 | 43.7±0.3 |
| **NLC²** | **32.7±0.7** | **18.4±0.3** | **23.5±0.3** | **57.7±0.9** | **35.6±0.5** | **44.0±0.6** |
| N+L+CL+CA+CL | 31.7±0.8 | 17.9±0.3 | 22.9±0.3 | 56.2±1.2 | 34.6±0.6 | 42.8±0.6 |

**Figure 4.** Mean changes in mR@100 (pp) for common predicates and for predicates unique to each variant, from the same predicate group of the baseline.

![Independent evaluation: mean recall of common and unique predicates](figures/fig4_common_unique_recall.png)

## Shared evaluation

All variants are tested on the baseline's test set, restricted to the predicates common to all variants: 21 for VG 1.2 and 22 for VG 1.4.

**Figure 5.** Mean changes in R@100, mR@100 and F1@100 (pp) from the VG150 baseline of the same version, with standard deviations.

![Shared evaluation: changes from the baseline](figures/fig5_shared_evaluation.png)

**Table 10.** Absolute scores, mean ± standard deviation over five seeds. Mean recall averages over all 50 training predicates although only 21 or 22 occur in the test set, so it is lower than in Table 9.

| Dataset | SGDet R@100 | SGDet mR@100 | SGDet F1@100 | PredCls R@100 | PredCls mR@100 | PredCls F1@100 |
|---|---:|---:|---:|---:|---:|---:|
| *Visual Genome 1.2* |  |  |  |  |  |  |
| VG150 1.2 | 29.7±0.7 | 8.6±0.2 | 13.3±0.3 | 54.5±1.4 | 16.9±0.3 | 25.8±0.5 |
| N | 28.8±1.6 | 8.6±0.3 | 13.2±0.5 | 52.9±2.9 | 16.9±0.5 | 25.6±0.9 |
| N+CL | 27.4±1.8 | 8.2±0.2 | 12.6±0.4 | 50.7±3.1 | 16.1±0.3 | 24.5±0.7 |
| N+L | 26.3±2.0 | 8.2±0.3 | 12.5±0.5 | 48.4±3.9 | 16.2±0.6 | 24.2±1.1 |
| N+CA | 27.8±1.1 | 8.4±0.2 | 12.9±0.3 | 51.5±2.2 | 16.2±0.5 | 24.6±0.8 |
| N+L+CA | 24.8±0.7 | 7.4±0.2 | 11.3±0.2 | 45.6±1.4 | 14.6±0.4 | 22.1±0.5 |
| N+L+CA+CL | 26.8±2.1 | 7.7±0.2 | 11.9±0.5 | 49.4±3.9 | 15.0±0.2 | 23.0±0.7 |
| N+L+CL | 25.7±1.9 | 7.8±0.2 | 12.0±0.5 | 47.0±3.7 | 15.3±0.5 | 23.0±0.8 |
| **NLC²** | **26.0±2.5** | **7.4±0.4** | **11.5±0.7** | **47.8±4.8** | **14.6±0.6** | **22.3±1.2** |
| N+L+CL+CA+CL | 24.8±1.8 | 7.5±0.3 | 11.5±0.4 | 45.4±3.5 | 14.8±0.5 | 22.3±0.8 |
| *Visual Genome 1.4* |  |  |  |  |  |  |
| VG150 1.4 | 32.8±1.3 | 9.6±0.1 | 14.9±0.2 | 56.3±1.9 | 17.8±0.4 | 27.1±0.5 |
| N | 33.4±1.1 | 9.6±0.2 | 15.0±0.3 | 57.4±1.8 | 17.8±0.4 | 27.1±0.5 |
| N+CL | 32.7±0.9 | 9.4±0.1 | 14.6±0.1 | 56.4±1.4 | 17.3±0.2 | 26.5±0.2 |
| N+L | 31.6±1.8 | 9.5±0.2 | 14.7±0.4 | 54.4±2.9 | 17.6±0.3 | 26.6±0.7 |
| N+CA | 31.9±2.0 | 9.5±0.3 | 14.6±0.5 | 55.0±3.1 | 17.4±0.5 | 26.4±0.7 |
| N+L+CA | 24.4±0.8 | 8.4±0.2 | 12.5±0.2 | 42.7±1.3 | 15.9±0.3 | 23.1±0.3 |
| N+L+CA+CL | 29.0±1.5 | 8.9±0.1 | 13.6±0.2 | 50.2±2.5 | 16.6±0.2 | 25.0±0.2 |
| N+L+CL | 30.1±2.0 | 9.2±0.2 | 14.1±0.3 | 52.0±2.9 | 17.2±0.2 | 25.9±0.5 |
| **NLC²** | **28.6±2.0** | **8.3±0.2** | **12.9±0.4** | **49.7±3.0** | **15.7±0.5** | **23.8±0.9** |
| N+L+CL+CA+CL | 26.7±1.8 | 8.3±0.4 | 12.6±0.5 | 46.5±3.0 | 15.6±0.7 | 23.3±1.0 |

**Figure 6.** VG 1.2: recall change of each common predicate from the baseline, averaged across the generated datasets.

| SGDet | PredCls |
|---|---|
| ![VG 1.2 SGDet recall change per common predicate](figures/fig6_common_recall_vg12_sgdet.png) | ![VG 1.2 PredCls recall change per common predicate](figures/fig6_common_recall_vg12_predcls.png) |

**Figure 7.** VG 1.4: recall change of each common predicate from the baseline, averaged across the generated datasets.

| SGDet | PredCls |
|---|---|
| ![VG 1.4 SGDet recall change per common predicate](figures/fig7_common_recall_vg14_sgdet.png) | ![VG 1.4 PredCls recall change per common predicate](figures/fig7_common_recall_vg14_predcls.png) |

**Common predicates:** `across`, `against`, `along`, `and`, `at`, `between`, `carrying`, `covering`, `eating`, `for`, `has`, `holding`, `near`, `of`, `playing`, `riding`, `says`, `to`, `under`, `watching`, `with`. VG 1.4 also has `using`.

## Other datasets

**Table 11.** Predicate vocabulary statistics of LAION-SG and of the public SVG-SG annotations (Stage 2), from the same lexical analysis.

| Metric | LAION-SG | SVG-SG |
|---|---:|---:|
| *Dataset size and predicate frequency* |  |  |
| Total Images | 542,005 | 93,305 |
| Relationships | 2,394,538 | 3,949,990 |
| Unique Predicates | 18,732 | 18,981 |
| Predicates occurring < 10 times | 14,196 (75.78%) | 15,875 (83.64%) |
| Mean Predicate Frequency | 127.831 | 208.102 |
| Average Words per Predicate | 2.6235 | 3.2241 |
| *Verb and positional vocabulary* |  |  |
| Number of Verbs | 3,760 | 4,399 |
| Unique Verb Lemmas | 2,175 | 2,479 |
| Reduction through Lemmatization | 42.15% | 43.65% |
| Passive Verb Forms | 103 | 674 |
| Number of Positionals | 367 | 836 |
| Predicates with Positional Information | 13,770 (73.51%) | 12,659 (66.69%) |
| *Annotation mistakes* |  |  |
| Malformed Predicates | 9,381 (50.08%) | 11,544 (60.82%) |
| with Noun | 7,250 | 7,923 |
| with Attribute | 532 | 1,907 |
| Full sentences & errors | 5,147 | 6,528 |

## How to reproduce

Run the [pipeline](../Dataset-Pipeline/README.md), [export](../Data-Tools/README.md) and [training](../SGG-Benchmark-Maelic/README.md) steps once per VG release.

| Result | Script | Output |
|---|---|---|
| Tables 1–4, Figure 1 | [VG_analysis.py](../Analysis/VG_analysis.py) | One column per dataset |
| Tables 5–6 | [VG150_analysis.py](../Analysis/VG150_analysis.py) | Sheet `metrics` |
| Table 7 | [REACT++.yaml](../SGG-Benchmark-Maelic/custom_configs/REACT++.yaml) | Training configuration |
| Table 8 | [run_cluster_sweep.py](../Dataset-Pipeline/run_cluster_sweep.py), then export, training and testing as for Table 9 | Sheets `SGG Metrics` and `SGG Metrics (Std)` |
| Table 9, Figure 3 | [run_testing_iterative_all_seeds_list.py](../SGG-Benchmark-Maelic/run_testing_iterative_all_seeds_list.py) | Sheets `SGG Metrics` and `SGG Metrics (Std)` |
| Figure 4 | Same as Table 9 | Sheet `Predicate Recall Summary` |
| Table 10, Figure 5 | [run_testing_iterative_comm_seeds_list.py](../SGG-Benchmark-Maelic/run_testing_iterative_comm_seeds_list.py) | Sheets `SGG Metrics` and `SGG Metrics (Std)` |
| Figures 6–7 | Same as Table 10 | Sheet `Predicate Recall` |
| Table 11 | [VG_analysis.py](../Analysis/VG_analysis.py) on LAION-SG and SVG-SG in VG's JSON layout | One column per dataset |

- **Checkpoint:** both evaluations use the last epoch, so pass `--ckpt_kind last` to the test scripts. Then average the seeds with `--aggregate_seeds --seeds 0 1 2 3 4`.
