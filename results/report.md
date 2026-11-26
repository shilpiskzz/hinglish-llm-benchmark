# Hinglish Sentiment Benchmark: Results & Failure Analysis

Benchmark size: 120 sentences (positive=40, negative=40, neutral=40)

## 1. Overall scores

| model                 |   accuracy |   macro_f1 |
|:----------------------|-----------:|-----------:|
| xlmr_sentiment        |      0.817 |      0.818 |
| qwen2.5_1.5b_instruct |      0.792 |      0.793 |
| lexicon_baseline      |      0.75  |      0.752 |
| indicbert_v2_probe    |      0.483 |      0.487 |
| muril_probe           |      0.492 |      0.477 |

## 2. Accuracy by phenomenon

| slice          |   n |   lexicon_baseline |   xlmr_sentiment |   muril_probe |   qwen2.5_1.5b_instruct |   indicbert_v2_probe |
|:---------------|----:|-------------------:|-----------------:|--------------:|------------------------:|---------------------:|
| ALL            | 120 |               0.75 |             0.82 |          0.49 |                    0.79 |                 0.48 |
| sarcasm        |   6 |               0    |             0.67 |          0.17 |                    0.5  |                 0.33 |
| negation       |  19 |               0.74 |             0.84 |          0.32 |                    0.74 |                 0.37 |
| contrast       |   6 |               0.5  |             0.67 |          0.17 |                    0.67 |                 0    |
| devanagari     |   6 |               0.67 |             1    |          0.5  |                    0.83 |                 0.67 |
| slang          |  14 |               0.71 |             0.71 |          0.5  |                    0.86 |                 0.57 |
| spelling_var   |  10 |               0.8  |             0.9  |          0.4  |                    0.5  |                 0.4  |
| intensifier    |   4 |               1    |             1    |          0.5  |                    1    |                 0.25 |
| no_phenomenon  |  60 |               0.85 |             0.83 |          0.6  |                    0.88 |                 0.57 |
| hindi_matrix   |  90 |               0.76 |             0.8  |          0.43 |                    0.76 |                 0.44 |
| english_matrix |  30 |               0.73 |             0.87 |          0.67 |                    0.9  |                 0.6  |

![](accuracy_by_phenomenon.png)

## 3. Failure taxonomy (number of errors per category)

| category           |   indicbert_v2_probe |   lexicon_baseline |   muril_probe |   qwen2.5_1.5b_instruct |   xlmr_sentiment |
|:-------------------|---------------------:|-------------------:|--------------:|------------------------:|-----------------:|
| contrast           |                    6 |                  3 |             5 |                       2 |                2 |
| negation           |                   12 |                  5 |            13 |                       5 |                3 |
| neutral_confusion  |                   10 |                  9 |            14 |                       5 |                5 |
| polarity_flip      |                   18 |                  0 |            11 |                       2 |                5 |
| sarcasm            |                    4 |                  6 |             5 |                       3 |                2 |
| script_mixing      |                    2 |                  2 |             3 |                       1 |                0 |
| slang              |                    5 |                  4 |             6 |                       2 |                4 |
| spelling_variation |                    5 |                  1 |             4 |                       5 |                1 |

![](failure_taxonomy.png)

![](confusion_matrices.png)

## 4. Hardest sentences (wrong for most models)

| text                                                    | label    | phenomena   |   n_wrong |
|:--------------------------------------------------------|:---------|:------------|----------:|
| Thanks a lot Indian Railways phir se 5 ghante late      | negative | sarcasm     |         5 |
| great ab light bhi chali gayi perfect day               | negative | sarcasm     |         5 |
| yeh app bahut kaam ki hai daily use ke liye             | positive | none        |         4 |
| itna sasta aur itna accha product mujhe expect nahi tha | positive | negation    |         4 |
| ye kya bakchodi hai yaar refund kab milega              | negative | slang       |         4 |
| shuru me slow tha lekin end bahut accha tha             | positive | contrast    |         4 |
| teacher ne aaj bahut acche se samjhaya                  | positive | none        |         4 |
| result dekh ke dil toot gaya                            | negative | none        |         4 |
| mujhe nahi pata kaunsa better hai                       | neutral  | negation    |         4 |
| kitna ghatiya gaana hai ye                              | negative | none        |         4 |

## 5. Example errors per category (best model)

**contrast**
- `price thoda zyada hai but quality bhi theek hai` - gold: neutral, predicted: positive
- `kuch kuch scenes acche the kuch boring` - gold: neutral, predicted: negative

**negation**
- `itna sasta aur itna accha product mujhe expect nahi tha` - gold: positive, predicted: negative
- `abhi tak result nahi aaya` - gold: neutral, predicted: negative
- `mujhe nahi pata kaunsa better hai` - gold: neutral, predicted: negative

**neutral_confusion**
- `usne bola wo late aayega` - gold: neutral, predicted: negative
- `kya tumne lunch kar liya` - gold: neutral, predicted: negative
- `yeh shop 9 baje khulti hai` - gold: neutral, predicted: negative

**polarity_flip**
- `teacher ne aaj bahut acche se samjhaya` - gold: positive, predicted: negative
- `team ne kamaal kar diya aaj` - gold: positive, predicted: negative
- `khana thanda tha aur taste bhi ghatiya` - gold: negative, predicted: positive

**sarcasm**
- `great ab light bhi chali gayi perfect day` - gold: negative, predicted: positive
- `Thanks a lot Indian Railways phir se 5 ghante late` - gold: negative, predicted: positive

**slang**
- `Bhai the food was ekdum mast` - gold: positive, predicted: negative
- `ye restaurant ka khana is next level` - gold: positive, predicted: negative
- `Paisa vasool movie hai full family entertainer` - gold: positive, predicted: neutral

**spelling_variation**
- `acha theek hai main dekh leta hoon` - gold: neutral, predicted: positive
