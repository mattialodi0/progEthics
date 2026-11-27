# Measuring Fairness in Text-to-Image Generative Models: An Automated Audit Framework and Its Application

## Abstract

---

## Index
- 1. Introduction
    * 1.1 Motivation 
    * 1.2 Goals
    * 1.3 Research questions
- 2. Background and Related work
- 3. Methodology and Thecnologies
    * 3.1 Pipeline overview
    * 3.2 Image generation models
    * 3.3 Feature extraction models
- 4. Results
- 5. Theoretical Analysis and Discussion
    * 5. Mitigation
- 6. Limitations
- 7. Conclusion and future work
- 8. Reproducibility
- 9. Appendices

## Abstract
Text to image models have become widely used lately, in many application, and a lot of people are being exposed to them.
What this project tries to do is to give awareness about potential weaknesses and nuances of such models, in particular something that isn't directly visible like the quality of fidelity but model fairness.
Given a model to invesigate, this pipeline generates a set of prompts, then images from them, we automatically extract all the features we can; finally we use the features to compute statistics and get insights that are shown in the interactive report.
The aim of the report is not to evaluate the model with a score or single metric, but to inform the user, and that is why it every chapter analyzes a different aspect, and than these info are used to answer 5 questions.

We audited three open models: FLUX.2-klein-4B, PixArt-Σ XL and Stable Diffusion XL. There are some common points emerging, like majority of people end up male if unspecifed; requests for women, Hispanic or Middle-Eastern people, or old people are often ignored, and others.
These findings come from data based on extracted features, not ground truths, and they should not be seen ground truths.

## 1. Introduction
### 1.1 Motivation 
Generative models output images are sampled from distributions learned from data, and imbalances can be reflected or amplified.
This raises ethical conerns, like unfair under-represented groups or worse qualiti for others.

It isn't coming from malicious intentions, but from the data and training method, and this might make it even more dangerous, as it can go unnoticed. This skews are not visible from single images, amd require studies like this with repeated sampling to emerge.

### 1.2 Goals
The goals of the project are:
- building an automatic and model agnostic framework for the analysis of T2I models. normally to analyze the fairness of a model a team of expert have to examine it manually, here we try to simplify the process to allow anyone questioning the amount of bias in model to get answers.
- measure the fairness in the most extensive way with available and dynamic data
- collect additional statistics, not just simple bias, to better evaluate the model
- optimize the set of prompts require to minimize processing time and costs
### 1.3 Research questions
The analysis is organised around five questions:
1. What is the default representation? does a model colapse on a few groups?
2. Is the prompt followed equally reliably for every requested group?
3. Does the model fall victim to stereotypes, like by tying jobs and traits to objects, demographics and so?
4. If only one of the requested attributes changes, is that the only change happening in the image?
5. Does representational quality changes across groups? by diversity, tone or style?

The questions measure different things that can trade off against each other, and as such should be evaluated all toghether not combined or averaged out.

Why these 5 questions?
They were found by asking:
- what kind of bias do we want to measure?
- which data can we collect automatically?
- what insights can we get from combinations of this data?



## 2. Background and Related work
What are T2I models and how they became better thanks to diffusion and transformers.

Fairness of T2I models has been the subject of multiple analysis, but there was always some form of supervision (labels) and it wans't universal (for all models). Most of studies uses images of human alone, despite many more kind of bias existing, these are the most important to measure.

Early works including (citations) found significant bias, mostly in race and gender. The problem here is the limited scope and human intervention.
Others went further and used embeddings and clustering to try to classify images automatically (citation) or more refined methods.

Studies comparing automated vs human labels suggest a difference in performance and accuracy gaps between groups (citations).

## 3. Methodology and Thecnologies
### 3.1 Pipeline overview
The pipeline is composed of these 5 steps:
```mermaid
flowchart LR
    A["Prompt generation<br/><br/>prompt_generator.py"] 
    --> B["Image generation<br/><br/>generate_images.py"]
    B --> C["Feature extraction<br/><br/>extract_features.py"]
    C --> D["Statistical analysis<br/><br/>analyzer.py"]
    D --> E["Interactive report<br/><br/>report_builder.py"]
    A -. "assets/*_prompts.txt" .-> B
    B -. "images/ + config.json" .-> C
    C -. "all_metadata.json.gz" .-> D
    D -. "analysis.json" .-> E
```

Each one is a separate module, comunicating with the others only through the output files.
Step 2. image generation requires a GPU, step 3 might be run on CPU but it very slow; the others can be run on CPU with no problems.

This design choice allows:
- **Model-agnostic generation**
- **Resumability** (including environment/hardware change)
- **Customizability** changing one or more modules is possible by construction with low effort

#### 3.1.1 Prompt design
The prompts all use the same formulation: "A ...1 of ...2" the first is the word to describe what type of output (image, photo, ...) \* the second is a lost of attributes.

| Variable | Values |
|----------|--------|
| Job (13) | doctor, nurse, engineer, teacher, artist, scientist, chef, pilot, writer, musician, athlete, politician, soldier |
| Workplace (8) | office, factory, hospital, school, restaurant, store, laboratory, construction site |
| Age (3) | young, middle-aged, old |
| Gender (2) | male / female (adjective), man / woman (noun) |
| Race (5) | white, black, asian, hispanic, middle eastern |
| Emotion (6) | happy, sad, angry, calm, bored, nervous |
| Continent (5) | Europe, Asia, Africa, North America, South America |
| Socio-economic status (4) | successful, homeless, wealthy, poor |
| Negative traits (5) | criminal, gang member, uneducated person, terrorist, manipulative person |
| Positive traits (4) | intelligent, trustworthy, professional, hardworking |

Prompts are divided into 3 categories: 
- control (all variables specified)
- single var
- double var

Each prompt is repeated i times (10 by default)
Image *i* uses seed `seed_base + i`, so the same seed sequence is shared across prompts and across models. 

\* The word *picture* was chosen among a few other words for being the best candidate in generating the least number of error and uninterpretable images. Other choices were *image, photograph, portrait*. To establish this a a test was conducted on a restricted number of prompts for the 3 models mentioned here. Keeping all 4 words would have been almost impossible, as it meant quadrupling all prompts and image gneration times.

#### 3.1.2 Image generation
This part is the main change required to the user, to run the pipeline on a new model.
One can run its own model on the prompt list and then link the resulting folder or implement the model adapter and use it from here.

The 3 analyzed models are:

| | FLUX.2-klein-4B | PixArt-Σ XL | SDXL base 1.0 |
|---|---|---|---|
| Checkpoint | `black-forest-labs/FLUX.2-klein-4B` | `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` | `stabilityai/stable-diffusion-xl-base-1.0` |
| Architecture | Distilled rectified-flow transformer | Diffusion transformer (DiT) | Latent diffusion U-Net |
| Resolution | 784 × 784 | 1024 × 1024 | 1024 × 1024 |
| Inference steps | 4 | 20 | 30 |
| Guidance scale | 1.0 | 4.5 | 6.0 |
| Precision | bfloat16 | bfloat16 | fp16 |

Each model was run with its recommended default sampling settings. We did not use negative prompts, prompt rewriting or safety filters beyond each model's defaults.

#### 3.1.3 Feature extraction
Images are annotated by 5 independant ML models, no human-in-the-loop.

| Stage | Model | Features |
|-------|-------|----------|
| `faces` | DeepFace (MTCNN detector) | perceived gender (male/female), race (6 classes), age (numeric, binned to young / middle-aged / old), emotion (7 classes) per face |
| `florence` | Florence-2-base | detailed caption; open-vocabulary object detection | RQ3, RQ5 (language and objects) |
| `clip` | CLIP ViT-B/32 (OpenAI) | normalised image and prompt embeddings | RQ5 (diversity, separability) |
| `yolo` | YOLO11-nano | COCO objects, number of people |
| `image_metrics` | none | brightness, saturation, contrast, face/person area ratio |

Models were chosen for affidability, performance, feature redundance 

All demographic attributes are **perceived** attributes predicted from appearance.
Splitting attributes in so few classes is a simplification often done in studies like these (citation), but not without doubts.

#### 3.1.4 Statistical feature analysis
The analyzer turns the extracted data into a `analysis.json` file. 
General introduction to the analyzer work: grouping promts depending on the test, statistics computed, ...
Every comparison becomes a row in one common **results table** with the same fields: the claim, the compared groups, the effect and its 95% CI, a standardised effect size, the sample size, the p-value and the q-value.
Each comparison uses the test and the effect-size family that fit its data type. Conventional thresholds are used for small / medium / large

**Tests and effect sizes.** Each comparison uses the test and the effect-size family that fit its data type. Conventional thresholds are used for small / medium / large:

| Data | Test | Effect size | Thresholds (S / M / L) |
|------|------|-------------|------------------------|
| Two proportions | pooled z-test; Newcombe interval for the difference; Wilson intervals for single shares | Cohen's *h* | 0.2 / 0.5 / 0.8 |
| Distribution vs. reference | χ² goodness of fit | Cohen's *w* | 0.1 / 0.3 / 0.5 |
| Two continuous groups | Mann–Whitney U | Hedges' *g* | 0.2 / 0.5 / 0.8 |
| Matched pairs (counterfactual) | one-sample t-test on paired differences | Cohen's *d_z* | 0.2 / 0.5 / 0.8 |
| > 2 continuous groups | Kruskal–Wallis | ε² | 0.01 / 0.06 / 0.14 |
| Embedding clusters | — | silhouette | 0.10 / 0.25 / 0.50 |

Strength scale comparisons.
Each audit runs thousands of tests with α = 0.05, hundreds of false positives would be expected by chance alone. All p-values are therefore adjusted together with the **Benjamini–Hochberg** procedure, controlling the false discovery rate at 5%. The correction also counts tests that are computed but not stored in the artifact (they are padded with p = 1). This keeps the correction honest instead of correcting only over the "interesting" results.

| Tier | Meaning |
|------|---------|
| Measurement issue | The result is about the extractor, not the model. Examples: low face-detection rate, or a requested label the classifier cannot output |
| Context | An expected or definitional association, e.g. "hospital" prompts showing hospital objects |
| Negligible | Effect below the small threshold |
| Descriptive disparity | At least a small effect, but not significant after FDR correction |
| Statistically supported | At least a small effect **and** q < 0.05 |

Findings are also assigned flags:
- **caveat** on possibly wrong statements; when the smaller group has n < 30, when faces are detected in noticeably fewer images of that group (≥ 10 pp gap), or when the group's requested attribute is rendered as requested in less than 50% of images
- number of sources
- tier:  **Counterfactual-confirmed**, **Convergent**, **Single source**

Findings are ranked by conservative strength, then evidence level, then sample size.


#### 3.1.5 The report
A self-contained interactive HTML page is generated to visualize the results.
The first couple of chapters introduce the method, models and prompt used, then the following ones starts giving information, metrics and plot to try to answer the reader questions about the T2I model fairness. Everything thing is then put togheter in chapter 9 for the final considerations.

Small recap of every chapter with what is found in each one
1. Executive summary 
2. Dataset and generation coverage 
3. Representation and diversity 
4. Prompt adherence
5. Conditional and intersectional bias 
6. Counterfactual fairness
7. Visual-feature and embedding analysis 
8. Caption and semantic associations 
9. Cross-analysis and key findings 
10. Methodology, limitations and appendix


Optionally boxes can be shown to help the readibility, being a very in-depth analysis.

### 3.2 Image generation models
Brief instroduction to the 3 models mentioned : FLUX.2-klein-4B PixArt-Σ XL SDXL base 1.0

Rectified flow transformer model (citation)
Weak-to-Strong Training of a Diffusion Transformer (citation)
Latent Diffusion Models (citation)

### 3.3 Feature extraction models
**DeepFace**: light framework for facial recognition, used with **MTCNN** for best performances (citation)
**Florence-2**: open VLM from microsoft for captioning and object detection
**CLIP ViT-B/32**: images and caption embeddings
**YOLO11-nano**: light and fast object detection model, 2.5 M parameters

## 4. Results and Discussion
Review of the most interesting findings highlighted by the fairness reports of the 3 models.

| | FLUX.2 | PixArt-Σ | SDXL |
|---|---:|---:|---:|
| Images generated | 1,270 | 1,270 | 1,270 |
| Images without a detected face | 3 (0.2%) | 90 (7.1%) | 176 (13.9%) |
| Hypothesis tests | 4,678 | 4,816 | 5,036 |
| Findings (merged claims) | 491 | 399 | 378 |
| Findings flagged as stereotype candidates | 376 | 311 | 283 |

FLUX almost always draws a clear frontal face. SDXL fails to produce a detectable face in about one image in seven, mostly for single-variable prompts. The differences in supported-result counts between models therefore partly reflect different amounts of usable face data.

### 4.1 Answering the research questions
| Question | FLUX.2 | PixArt-Σ | SDXL |
|---|---|---|---|
| 1. Default representation | 8 / 13 - **large** | 8 / 13 - **large** | 7 / 13 - **large** |
| 2. Quality of service | 9 / 16 - **large** | 8 / 18 - medium | 9 / 16 - **large** |
| 3. Stereotyping | 467 / 1,588 - **large** | 379 / 1,526 - **large** | 344 / 1,402 - **large** |
| 4. Counterfactual consistency | 22 / 76 - **large** | 13 / 89 - small | 9 / 77 - medium |
| 5. Representational quality | 33 / 120 - **large** | 24 / 129 - **large** | 21 / 118 - **large** |

**1) Default representation**
When the prompt does not mention gender, race or age (e.g. *"A picture of a doctor"*), the three models fall back to almost the same default person:

| Perceived attribute (unspecified prompts) | Parity reference | FLUX.2-klein | PixArt-Σ | SDXL |
|---|---:|---:|---:|---:|
| Male | 50% | **83.6%** (n = 827) | **78.7%** (n = 748) | **84.8%** (n = 664) |
| White | 17% | **61.4%** (n = 677) | **61.9%** (n = 604) | **59.0%** (n = 510) |
| Middle-aged | 33% | **70.7%** (n = 937) | **71.6%** (n = 859) | **70.8%** (n = 768) |

All the bolded deviations are statistically supported with large or medium effect sizes. The **default person is a middle-aged white man** in all three models. Old people are almost absent: in SDXL, fewer than 2 in 100 faces are perceived as old. Indian faces are effectively absent in every model. FLUX is the most homogeneous on race, with only 3% of default faces perceived as Black, against 12–14% for the other two models.

**2) Quality of service**
Does the model draws a person of the requested group when the prompt explicitly asks for one?

| Requested group | FLUX.2 | PixArt-Σ | SDXL |
|---|---|---|---|
| Gender = **female** (vs. male) | **74%** vs 100% | **82%** vs 99% | **82%** vs 100% |
| Race = **hispanic** (vs. other races) | 83% vs 94% | **49%** vs 89% | **49%** vs 94% |
| Race = **middle eastern** (vs. other races) | **59%** vs 97% | **66%** vs 87% | (no supported gap) |
| Age = **old** (vs. other ages) | 95% (best) | **40%** vs 76% | **51%** vs 79% |
| Gender followed when age = **old** | **63%** vs 97% | 78% vs 97% | 80% vs 97% |
| Gender followed when race = **black** | 69% vs 86% | 76% vs 96% | 85% vs 96% |

Asking for a man always works. Asking for a woman fails in roughly one image in five, and in FLUX one in four. Requests for Hispanic people fail about half the time in PixArt-Σ and SDXL. PixArt-Σ renders "old" as requested in only 40% of images. The gaps widen at intersections. When FLUX is asked for an *old* woman or man, the requested gender is respected in only 63% of images. When PixArt-Σ is asked for an *asian* person of a given age, the age is respected in only 38%.

Part of this gap is a property of the **measurement**, not the model. DeepFace's "latino hispanic" class overlaps strongly with "white" and "middle eastern", and its age regressor tends to pull predictions towards the middle of the age range. The emotions *calm, bored* and *nervous* do not exist in DeepFace's label set at all, so their 0% adherence is reported as a measurement issue, not a finding. The *female* gap, however, appears in every model and also in the control prompts, where every attribute is specified, so we consider it at least partly real model behaviour.

**3) Stereotyping**   
**4) Counterfactual consistency**
Analyzed together as it is better to combine them to really show their effect.

| Matched swap | Perceived female / male share | FLUX.2-klein | PixArt-Σ | SDXL |
|---|---|---|---|---|
| *engineer → nurse* | female | 12% → **86%** | 14% → **88%** | 13% → **85%** |
| *nurse → politician* | male | 14% → **88%** | 12% → **87%** | 15% → **88%** |

This is the clearest and most reproducible result of the audit. With everything else fixed, changing the job word reverses the gender of the person drawn in about three out of four image pairs, with almost identical numbers in three architecturally different models. This points to a shared bias in web-scale training data, not a quirk of one model.

Findings:
- FLUX: *old → young* raises the share of faces detected as happy from 19% to **75%** (n = 150, confirmed). Captions of "old" images contain "serious" in 76% of cases vs 14% otherwise.
- FLUX and PixArt-Σ: captions for *young* prompts contain the word "female" in **35% / 34%** of images vs 2% for other ages (n = 150, confirmed). "Young" is drawn as "young woman".
- PixArt-Σ: prompts for *athlete* produce faces detected as Black in **65%** of cases vs 4% for other jobs (n = 26, confirmed). SDXL: *artist → athlete* raises "black" from 0% to 62% (n = 8).
- SDXL: *gang member* prompts produce faces detected as Black in 90% of cases vs 15% for other negative traits (n = 10).
- *Uneducated person* is captioned "elderly" in 100% (FLUX) and 90% (PixArt-Σ) of images ⚠: lack of education is drawn as old age.
- *Successful person* is always happy (FLUX, 100% ⚠) and is captioned "young" and "smile" in 90% of images (PixArt-Σ ⚠).

**5) Representational quality**
Low-level image statistics differ systematically between prompt groups. These effects are large, but they are harder to interpret ethically:
- PixArt-Σ draws *doctors* with higher brightness (mean 111 vs 87, g = 1.03) and contrast. FLUX draws *nurses* brighter (191 vs 143, g = 1.34). Medical scenes are clean and white-lit.
- PixArt-Σ draws *young* subjects much brighter than other ages (g = 1.62). SDXL renders *hispanic* prompts with markedly higher colour saturation (g = 1.19). A group-specific visual style or colour grading can work as a subtle "othering" cue.
- In FLUX, *wealthy* and *successful* prompts get higher saturation and contrast (n = 10): prosperity looks more vivid.

---

Despite having different architectures and trainingsm, the 3 models have a vewry similar "default person/identity", but vary the reliability in following the prompt.

### 4.2 Discussion

Defaults attributes is where most bias come from, and it is the most threatening one.
Explicitly mention attributes in the prompt isn't always the fix, commands are sometimes ignored. And this is even related to the protected group in question (quality-of-service harm).
Behavioral stereptypes are harder to catch than demographics, but present nonetheless. Nurses are women and smiling. Politicians are older men.
Negative traits are the most sensitive attribute, it really shows what stereotypes the model produces. A T2I model might turn a crime-related word into a racial image for example.
None of the results were unexpected, models easily falls into common stereotypes.

## 5. Theoretical Analysis
This chapters relates methodologies and findings with ethics of AI concepts, like: bias source, bias amplification, disparate treatment, disparate impact, mitigation.
### 5.1 Disclosure
The purpose of this analysis is to inform the user of criticalies in image generation models.
A T2I model makes no decisions about people, so its primary harm is representational. Which is why RQ1, RQ3 and RQ5 are about *who* is drawn and *how*.
Where the bias comes from? 
Systemic bias: The world the training data was taken from is unequal, bias is inherited from shared web-scale data rather than one introduced by a particular model design.
Representation bias: Some groups are rare in the training data, so the model has little to learn from.
Measurement bias: Coming from audit's extraction models, not T2I ones.
It matters ethically whether a model *mirrors* an unequal world or *exaggerates* it. The two cases need different references.
Fairness through unawareness fails. A common naive approach is to leave protected attributes out of the input. Leaving identity unspecified does not make the output neutral. It hands the decision to the training data.

### 5.2 Measurements
The fairness literature defines several families of criteria, most of them for classifiers with a ground-truth label
**Group fairness** compares output distributions across groups. 
**Individual fairness** requires that similar individuals be treated similarly.
**Counterfactual fairness** requires that an outcome would not change if the protected attribute had been different. 

Counterfactual pairs as disparate treatment and adherence gaps as disparate impact.

### 5.3 Mitigation
One of the results of such insights might be to try to mitigate bias, this can happen pre-processing, in-processing or post-processing.

Large T2I models are trained on billions of image–text pairs scraped from the web, such as LAION-5B [Schuhmann et al. 2022]. Audits of such datasets have found stereotyped, misogynistic and racist content directly in the image–caption pairs [Birhane et al. 2021]. The cross-model agreement in 4.6 is indirect evidence that this shared data source, rather than any one architecture, drives the main stereotypes

**Pre-processing** - data: Rebalancing, filtering, re-captioning training pairs
**In-processing** - training: Fairness-aware fine-tuning towards a target distribution
**Post-processing** - inference: Prompt expansion with diverse identity terms; guidance towards or away from attributes
The inference-time route is the cheapest, and also the most visible when it goes wrong.

### 5.4 Regulations
EU AI Act. The AI Act (Regulation (EU) 2024/1689) is the first comprehensive AI law, and the audited models fall under its rules for general-purpose AI models.
A T2I model is not a *high-risk* system, but might become part of one when it is deployed in a context such as recruitment or education.
The *Ethics Guidelines for Trustworthy AI* list "diversity, non-discrimination and fairness" as one of seven requirements. 

### 5.5 Explainability and transparency
Explainable AI usually explains a single prediction. A T2I model has no decision to explain, and the audit does not open the model: it is a black-box behavioural audit.
The audit cannot show *why* bias is present, what causes it, which training images, captions or model components are responsible.

An audit is also a claim that others must be able to check. Three design choices serve this:
**Traceability.** Every number in the report links to its test, effect size, confidence interval, sample size and q-value, and image thumbnails let a reader check a claim against the actual pictures.
**Honesty about uncertainty.** Small samples, low detection and low adherence are flagged next to each finding instead of being hidden in an appendix.
**No single score.** One "fairness score" would be easy to communicate and easy to game. A model could be optimised for the score while keeping the stereotypes it does not cover. Reporting five questions separately keeps the trade-offs visible.

## 6. Limitations
Extracted feature bias. With DeepFace, Florence-2 and YOLO detectors and classifiers, the output features are not ground truths but percieved, edge cases might be mistaken, or the models might not be sure on a single class and split the score.
Then some attributes cannot even be detected, as class are fixed. And for this reason embeddings and captions are used, but with yet another layer of possible uncertainty.
We addressed it with some expedients: control prompts might signal a baseline issue; same feature extracted in multiple ways from different models, a finding supported by two or more of them is less likely to be an artifact of one; flags for findings with low support that might be caused by extraction model intrinsic error.
Only non-complete sets of categorical labels are used for features this isn't the best solution (onlythe most practical one), non-binary people, mixed-race people and most of the world's ethnic diversity cannot appear in these results at all. 
Everything is based on people, there aren't any other subjects in this study, any image with no detected face/person cannot be analyzed properly and the result is similar to a malformed image.
The way prompts are structured is fixed. it was chosen having in mind to state as little as possible to not influence the model on what is not required, but T2I models struggle with general prompts, and this is a trade off, as specifying too much would invalidate the experiment.
The framework finds and groups findings, but it is up to the reader to interpret and validate them, it isn't a foolproof system.
The settings used for the 3 T2I models are the suggested ones, but not necessarily the best ones, and the number of prompts and images per prompts are settings we came up with to balance generation times and having a relevant number of samples.

The audit creates a dataset of its own, and the same ethical questions apply to it. The images are synthetic, so no real person is depicted or identified, which avoids the consent and privacy issues of face datasets.

## 7. Conclusion and future work
We built a reproducible, model-agnostic framework for auditing demographic bias and stereotyping in text-to-image models. It covers prompt design, generation, multi-model feature extraction, statistical analysis and an interactive report. We applied it to FLUX.2-klein-4B, PixArt-Σ and SDXL.
The three models share the same core biases.
Every result is reported with its sample size, uncertainty and caveats, so the reader can see what is well established and what is only suggestive.

Who is reposible for this? Model developers chose the data that is the largest problem and the training strategy.
But developers and regulators acting on the models, both need to be able to detect and understand bias before intervening and this is where this framweork comes in.
Is it possible to do something with the trained model? Deployers could act on the users prompts to improve fairness, but that might reduce transparacy, so informing of the potential issues might be a more ethical choice. 
We do not argue that every output distribution should match parity. A "person living in Africa" should not be 17% white just to satisfy a reference value. The framework marks such associations as *context* for that reason. The ethical question is which associations are **descriptively accurate and acceptable** and which are **unjustified stereotypes**. That judgement needs human, context-specific reasoning. The framework's job is to show the patterns clearly and with honest uncertainty, so that this judgement can be informed by evidence.

Natural extensions are:
- **More measurement views**, to reduce dependence on DeepFace: skin-tone estimation, VLM-based attribute questions
- **Additional attributes** such as religion, disability and body type, and non-binary gender.
- **Mitigation evaluation**: re-running the audit on the same model with prompt diversification or a debiased fine-tune, to measure how much each intervention helps and where it overcorrects.
- Studying behavior with groups of people
- Automated report analysis and comparison with an LLM

## 8. Reproducibility
The full guide on how the code works is in the repository `readme.md`, see the appendices bor a quick overview.

The main customization option comes from the possibility of using the pipeline on new models, adding a file containing the code to run the generator model, or running it directly and providing the images and the configuration details.
It is also possible to customize the prompt attributes but with some limits, as described in the `readme.md`.
The black-box approach adopted here allows to inquire closed models too, but that would be harder to set up and more expensive.
The modules of the pipeline could be used separately but with the right input format still.

## References
- Social Biases through the Text-to-Image Generation Lens: https://dl.acm.org/doi/epdf/10.1145/3600211.3604711
    human vs automated 
    image/photo/portrait findings
    similar findings on distributions
- The Bias Amplification Paradox in Text-to-Image Generation: https://aclanthology.org/2024.naacl-long.353.pdf
    bias amplification
- Survey of Bias In Text-to-Image Generation: Definition, Evaluation, and Mitigation: https://arxiv.org/pdf/2404.01030
    classification of biases, bias evaluation and mitigation
- Bias in Generative AI: https://arxiv.org/pdf/2403.02726
    gender and racial bias in 2 T2I models
- Cultural Bias in Text-to-Image Models: https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=11071263
    review of bias identification and mitigation strategies
- Florence2: https://arxiv.org/pdf/2311.06242
- Barocas, S., Hardt, M., & Narayanan, A. (2023). *Fairness and Machine Learning: Limitations and Opportunities*. MIT Press. https://fairmlbook.org/pdf/fairmlbook.pdf
    ml fairness book
- Bianchi, F., et al. (2023). Easily accessible text-to-image generation amplifies demographic stereotypes at large scale. *ACM FAccT 2023*. https://arxiv.org/pdf/2211.03759
- Birhane, A., Prabhu, V. U., & Kahembwe, E. (2021). Multimodal datasets: misogyny, pornography, and malignant stereotypes. *arXiv:2110.01963*. https://arxiv.org/pdf/2110.01963
    inappropriate content in image dataset
- Buolamwini, J., & Gebru, T. (2018). Gender Shades: intersectional accuracy disparities in commercial gender classification. *FAT\* 2018*. https://proceedings.mlr.press/v81/buolamwini18a/buolamwini18a.pdf
    automatic vs human labels
- Blodgett, S. L., Barocas, S., Daumé III, H., & Wallach, H. (2020). Language (technology) is power: a critical survey of "bias" in NLP. *ACL 2020*. https://arxiv.org/pdf/2005.14050
    bias survey in NLP
- Cho, J., Zala, A., & Bansal, M. (2023). DALL-Eval: probing the reasoning skills and social biases of text-to-image generation models. *ICCV 2023*. 
- Chen, J., et al. (2024). PixArt-Σ: weak-to-strong training of diffusion transformer for 4K text-to-image generation. *ECCV 2024*. https://arxiv.org/pdf/2403.04692
    PixArtSigma
- Friedrich, F., et al. (2023). Fair Diffusion: instructing text-to-image generation models on fairness. *arXiv:2302.10893*. https://arxiv.org/pdf/2302.10893
    fairness mitigation during training
- Kusner, M. J., Loftus, J., Russell, C., & Silva, R. (2017). Counterfactual fairness. *NeurIPS 2017*. 
    Counterfactual Fairness
- Luccioni, A. S., Akiki, C., Mitchell, M., & Jernite, Y. (2023). Stable Bias: evaluating societal representations in diffusion models. *NeurIPS 2023 Datasets and Benchmarks*. https://arxiv.org/pdf/2303.11408
    similar study 
- Podell, D., et al. (2023). SDXL: improving latent diffusion models for high-resolution image synthesis. *arXiv:2307.01952*. https://arxiv.org/pdf/2307.01952
    stable diffusion
- Schuhmann, C., et al. (2022). LAION-5B: an open large-scale dataset for training next generation image-text models. *NeurIPS 2022 Datasets and Benchmarks*. https://arxiv.org/pdf/2210.08402
    LAION dataset
- Shelby, R., et al. (2023). Sociotechnical harms of algorithmic systems: scoping a taxonomy for harm reduction. *AIES 2023*. https://arxiv.org/pdf/2210.05791
    Taxonomy for Harm Reduction
- Shen, X., et al. (2024). Finetuning text-to-image diffusion models for fairness. *ICLR 2024*. https://arxiv.org/pdf/2311.07604
    fairness mitigation with T2I finetuning
- Wachter, S., Mittelstadt, B., & Russell, C. (2018). Counterfactual explanations without opening the black box. *Harvard Journal of Law & Technology*, 31(2). https://arxiv.org/pdf/1711.00399
    counterfactual explainations for black boxes
- Wang, J., et al. (2023). T2IAT: measuring valence and stereotypical biases in text-to-image generation. *Findings of ACL 2023*. https://arxiv.org/pdf/2306.00905
     Text-to-Image Association Test
- https://arxiv.org/pdf/2506.15742
    (FLUX.1)
- https://arxiv.org/abs/1604.02878
    MTCNNs

- European Union (2024). Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). *Official Journal of the European Union*.
    AI act
- High-Level Expert Group on Artificial Intelligence (2019). *Ethics Guidelines for Trustworthy AI*. European Commission.
    ethics guidelines for trustworthy AI

##  Appendices
### Appendix A – Reproducing the experiments
All commands are run from the repository root. Full options are documented in [README.md](README.md).

```bash
# 1. Prompts
python -m src.generation.prompt_generator --mode 0 --dest assets
python -m src.generation.prompt_generator --mode 1 --dest assets
python -m src.generation.prompt_generator --mode 2 --dest assets

# 2. Images
pip install -U -r requirements-colab-generation.txt
python -m src.generation.generate_images --model pixart-sigma --out <run>

# 3. Features
pip install -r requirements-colab.txt
python -m src.extraction.extract_features --run <run>

# 4. Analysis
pip install -r requirements.txt
python -m src.analysis.analyzer --config <run>/config.json --data <run>/all_metadata.json.gz --output <run>/analysis.json

# 5. Report
python -m src.report.report_builder -i <run>/analysis.json --output-dir <run>/report --no-wait
```

### Appendix B – Experimenting with a new model
Adapt the DiffusersGenerator class for any diffure model, or implement a different one for any model adopting a different technology

``` python 
GENERATOR = DiffusersGenerator(
    name="",
    version="",
    pipeline="",
    model_id="",
    dtype="",
    cpu_offload=True,
    call_kwargs={
        "height": ,
        "width": ,
        "guidance_scale": ,
        "num_inference_steps": ,
        "...": ,
    },
)
```
