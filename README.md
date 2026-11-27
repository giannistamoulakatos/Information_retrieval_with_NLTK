# Information Retrieval with NLTK

Two small Natural Language Processing (NLP) assignments written in **Python** with the
**NLTK** library:

1. **Language identification**: detecting the language of an unknown text.
2. **Part-of-speech (POS) tagging**: building, chaining and evaluating different kinds of taggers trained on the Brown corpus.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-green)
![Status](https://img.shields.io/badge/status-coursework-lightgrey)

## Table of Contents

- [Technologies](#technologies)
- [Repository Structure](#repository-structure)
- [Part 1 – Language Identification](#part-1--language-identification)
- [Part 2 – POS Taggers](#part-2--pos-taggers)
- [Getting Started](#getting-started)
- [Known Issues](#known-issues)
- [Authors](#authors)

## Technologies

- **Python 3**
- **[NLTK](https://www.nltk.org/)**: corpora (`udhr`, `brown`), tokenizer, POS taggers (`DefaultTagger`, `UnigramTagger`, `BigramTagger`), metrics
- **[langid](https://github.com/saffsd/langid.py)**: a pre-trained language identification library

## Repository Structure

```
.
├── part_1_detect_lunguage_ilias_chatzidimou.py   # Part 1 – language identification
├── part_2_tagger_STAM.py                         # Part 2 – POS taggers
└── README.md
```

## Part 1 – Language Identification

The script contains two approaches to identifying a language:

- **NLTK-based approach** (`identify_language`):
  1. Reads the text of the *Universal Declaration of Human Rights* (`udhr` corpus) for a list of 19 candidate languages (English, French, Spanish, German, Italian, Portuguese, Dutch, Danish, Swedish, Finnish, Norwegian, Polish, Hungarian, Romanian, Czech, Slovak, Croatian, Bulgarian and Greek).
  2. Computes the character frequency distribution of each language and of the unknown text.
  3. Compares them with the **Spearman rank correlation** and picks the language with the highest score.
- **`langid` approach**: classifies the text with the `langid` library. This is the part that runs when the script is executed.

To test it, replace the placeholder `unknown_text` at the bottom of the file:

```python
unknown_text = "Bonjour tout le monde"
identified_language = langid.classify(unknown_text)[0]
print("Identified language:", identified_language)   # fr
```

## Part 2 – POS Taggers

Builds several part-of-speech taggers and measures their accuracy on the
[Brown corpus](https://www.nltk.org/book/ch02.html):

| Step | Taggers | Training data |
|------|---------|---------------|
| Pre-trained tagger | `nltk.pos_tag` on a sample sentence | – |
| Default tagger | `DefaultTagger('PRP')`, tags every word the same | – |
| Unigram chain | Three `UnigramTagger`s, each falling back to the previous one (`backoff`) | Brown categories `news`, `adventure`, `humor` |
| Bigram chain | Three `BigramTagger`s with backoff | Brown categories `mystery`, `hobbies`, `learned` |
| Combination taggers | Default → Unigram → Bigram and Default → Bigram → Unigram, with different default tags (`RB`, `IN`, `JJ`) | `learned`, split into training and test sets at 2000, 500 and 1500 sentences |

The script prints the accuracy of every tagger, so the effect of the **backoff order**,
the **training size** and the **default tag** can be compared.

## Getting Started

### Prerequisites

- Python 3
- The libraries and NLTK data below

```bash
pip install nltk langid
```

```python
import nltk
nltk.download("udhr")                       # Part 1
nltk.download("brown")                      # Part 2
nltk.download("punkt")                      # tokenizer
nltk.download("punkt_tab")                  # tokenizer (newer NLTK versions)
nltk.download("averaged_perceptron_tagger") # pre-trained tagger
nltk.download("averaged_perceptron_tagger_eng")  # pre-trained tagger (newer NLTK versions)
```

### Run

```bash
python part_1_detect_lunguage_ilias_chatzidimou.py
python part_2_tagger_STAM.py
```

## Known Issues

- **Part 1:** `identify_language` is defined but never called, so the printed result comes
  only from `langid`. In addition, the NLTK `udhr` file ids are named after the language
  (for example `English-Latin1`) and not with codes such as `eng`, so the lookup by code
  will probably return an empty text. Spearman correlation in NLTK also expects ranked
  data (see `nltk.metrics.spearman.ranks_from_sequence`) rather than a raw `FreqDist`.
- **Part 2:** each tagger is evaluated on the same sentences it was trained on, so the
  first six accuracy values measure training accuracy and are higher than what the taggers
  would achieve on new text. The combination taggers do use separate training and test
  sets.
- **Part 2:** `tagger.evaluate()` is deprecated in recent NLTK versions in favour of
  `tagger.accuracy()` and may print a warning.

## Authors

- **Part 1** (language identification): classmate **Ilias Chatzidimou**
- **Part 2** (POS taggers) and repository: **Giannis Tamoulakatos** – [@giannistamoulakatos](https://github.com/giannistamoulakatos)
