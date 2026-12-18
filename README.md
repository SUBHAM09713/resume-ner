# Resume NER: pulling names, degrees, companies and skills out of real resumes

![tests](https://github.com/SUBHAM09713/resume-ner/actions/workflows/tests.yml/badge.svg)

A fine-tuned RoBERTa token classifier that finds 10 kinds of entities in raw resume text. It is
compared with a rules + dictionary baseline using 5-fold cross-validation, and the labels
themselves are checked for gaps.

**Result:** entity F1 **0.55** (exact span) / **0.68** (overlapping span), against **0.31 / 0.46**
for the baseline. Names, degrees, colleges and locations work well. Skills and company names do
not, and part of the reason is how this dataset was labelled.

## Data

[200 real resumes from Indeed](https://github.com/DataTurks-Engg/Entity-Recognition-In-Resumes-SpaCy),
hand-annotated by DataTurks. That's about 3,100 labelled spans in 10 types: name, email,
designation, company, location, college, degree, graduation year, years of experience and skills.

The raw annotations need cleaning before training (`src/data.py`, with every fix counted):

| problem | fix | spans affected |
|---|---|---|
| end offsets are inclusive | use `text[start:end + 1]` | all |
| offset doesn't match the labelled text | move it to where the text is (within 60 characters) or drop it | 217 moved, 4 dropped |
| spans overlap (e.g. a company inside a skills block) | keep the earlier, longer span | 97 dropped |
| label "UNKNOWN" | drop | 4 |
| leading/trailing whitespace in spans | trim | – |

After cleaning: **3,085 spans**. The tokenizer can represent 99.6% of them exactly, so token
boundaries cost almost nothing.

## Method

- **Baseline** (`src/baseline.py`): the first line is the name, a regex finds the Indeed profile
  link (which this dataset labels as the email), and a year near a degree is the graduation year.
  Designations, companies, locations, colleges and degrees come from a dictionary of every string
  labelled in the training folds. Skills and years of experience are left out of the dictionary:
  short strings like "Java" match everywhere, and including them dropped precision to about 2%.
- **Model** (`src/model.py`): `roberta-base` fine-tuned for BIO token tagging in plain PyTorch.
  Resumes average about 900 tokens, more than the model reads at once. So each one is cut into
  overlapping 510-token windows, and a token seen in two windows gets the average of both predictions.
  Settings: 8 epochs, learning rate 3e-5, batch 4, mixed precision, about 3.3 minutes per fold on an RTX 3050.
- **Evaluation** (`src/cv.py`): 5-fold cross-validation over resumes, so every resume is predicted
  once by a model that never saw it. Scoring is per entity: *exact* means the predicted span equals
  the labelled span, and *overlap* means same type with overlapping characters.

## Results

![F1 by entity type](assets/f1_by_type.png)

| entity | labelled | baseline F1 | RoBERTa F1 (exact) | RoBERTa F1 (overlap) |
|---|---|---|---|---|
| NAME | 205 | 0.98 | **0.99** | 0.99 |
| DEGREE | 267 | 0.23 | **0.75** | 0.82 |
| LOCATION | 372 | 0.17 | **0.69** | 0.77 |
| COLLEGE | 287 | 0.13 | **0.65** | 0.80 |
| EMAIL | 228 | 0.55 | **0.60** | 0.73 |
| DESIGNATION | 458 | 0.26 | **0.59** | 0.75 |
| GRAD_YEAR | 217 | 0.39 | **0.51** | 0.51 |
| COMPANY | 616 | 0.34 | **0.47** | 0.60 |
| YEARS_EXP | 38 | 0.00 | **0.21** | 0.44 |
| SKILLS | 397 | – | **0.17** | 0.42 |
| **all (micro)** | 3,085 | 0.31 | **0.55** | 0.68 |

Across the 5 folds, micro F1 is 0.554 ± 0.014 for RoBERTa and 0.313 ± 0.040 for the baseline.
RoBERTa wins in every fold.

What the numbers say:

- **The model learned context, not just strings.** The dictionary knows every college name in the
  training folds and still gets 0.13. Most colleges in a new resume are ones it has never seen.
  RoBERTa gets 0.65 because it recognises *where* a college name sits in a resume.
- **Skills are a boundary problem.** Labelled skills are long, loosely defined blocks (median 27
  characters, some whole sections). The model usually finds the right region, giving an overlap
  F1 of 0.42, but rarely the exact same start and end, giving an exact F1 of 0.17.
- **Graduation year is hard for a good reason.** Resumes are full of years (job dates,
  certifications), and which one is the graduation year depends on the layout.

## How complete are the labels?

If annotators skip some mentions, a model that finds them is marked wrong. So I counted, for every
string labelled in a resume, how often the *same string appears again in that resume with no label*
(`src/audit.py`):

| entity | mentions | unlabelled | share |
|---|---|---|---|
| EMAIL | 280 | 51 | **18%** |
| COMPANY | 779 | 98 | **13%** |
| DESIGNATION | 521 | 51 | 10% |
| LOCATION | 401 | 18 | 4% |
| COLLEGE, DEGREE, NAME | 768 | 9 | ~1% |

The Indeed profile link often appears twice in a resume, and annotators labelled only one. Company
names repeated throughout the work history are labelled inconsistently. Both of these depress the
measured precision for EMAIL (0.50) and COMPANY (0.43).

The gap shouldn't be overstated, though. Only **115 of the model's 1,897 false positives (6%)** are
an exact copy of a string labelled with the same type elsewhere in that resume. Most errors are real
errors or boundary disagreements, not missing labels. The measured scores are a modest
underestimate, not a large one.

## Limitations

- 200 resumes is small. Each fold's test set has 40, so per-type scores for rare types (years of
  experience: 38 spans in total) are noisy.
- All resumes use Indeed's format, and 166 of the 200 mention an Indian city or state. Other
  layouts and countries would need new labels.
- Settings (epochs, learning rate) were fixed from common practice, not tuned per fold. Tuning would
  need a validation split inside each fold, which 160 training resumes can barely afford.
- Overlapping spans were resolved by a fixed rule, and the 97 dropped spans are mostly companies
  inside skills blocks. A model that allows nested entities could keep them.

## Run it

```bash
pip install -r requirements.txt
python -m src.cv        # downloads the data, ~17 min on a 4 GB GPU (SMOKE=1 for a 2-minute check)
pytest -q               # 5 tests: cleaning, BIO round trip, scoring, baseline
```

Results go to `results/metrics.json` and the chart to `assets/`.

```
src/data.py       download + cleaning, with counts of every fix
src/bio.py        BIO tags, sliding windows, tags -> character spans
src/model.py      RoBERTa fine-tuning and windowed prediction
src/baseline.py   rules + dictionary baseline
src/spans.py      exact and overlap entity scoring
src/audit.py      label-completeness checks
src/cv.py         5-fold cross-validation, writes all results
```
