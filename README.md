# phishing-email-detector

You give it an email in English, it tells you how suspicious it looks and which words caused that. I'm a computer engineering student interested in security, and I wanted a project that mixes security with machine learning.

You can try it here: https://egemensavascioglu.com/phishing (it runs in your browser, the email isn't sent anywhere)

## Results

On a normal random train/test split it gets 98% F1. That looks great, but it's misleading.

The dataset is made of 6 different email collections. If you train on 5 of them and test on the one that's left out, it gets worse:

| Left out | F1 | Caught | False alarms |
|---|---|---|---|
| CEAS_08 | 0.91 | 92% | 8.9% |
| Enron | 0.86 | 88% | 17.1% |
| SpamAssassin | 0.91 | 95% | 6.0% |
| Ling | 0.85 | 91% | 4.2% |
| Nigerian Fraud | - | 99% | - |
| Nazario (real phishing) | - | **64%** | - |

(Nigerian Fraud and Nazario only have bad emails, so there's no F1 or false alarm rate for them.)

So it catches only 64% of real phishing when it hasn't seen that collection before.

Why? The collections look very different from each other. The same type of model can guess which collection a normal email came from 98% of the time. So it can partly cheat by learning the collection instead of learning what phishing looks like. You can even see it in the word list: `monkey org` is one of the most suspicious terms, and that's just the domain of the person who collected the phishing emails.

## What it gets wrong

Misses:
- "your password will expire" emails
- fake file sharing emails ("you have received a file", "a contract was shared with you")
- fake "you have blocked messages" emails
- anything that isn't English

Most of the emails in the data are from before 2010 and this kind of phishing wasn't common then.

False alarms:
- normal shop newsletters with discounts
- spam filter reports, because they contain the subjects of the spam

## How it works

1. Clean the text. Links become `urltoken`, addresses become `emailtoken`, numbers become `numtoken`. If links were deleted, the model couldn't know there was one. If they were kept, it would memorize websites.
2. Remove duplicate emails, otherwise the same email can be in both train and test.
3. TF-IDF on single words and word pairs (20,000 max).
4. Logistic regression. Every word gets a weight and the result is basically their sum.
5. Save the weights as JSON so the website can do the same calculation in TypeScript.

I went with logistic regression instead of something like BERT because it's small enough for a web page and you can see why it gave an answer.

It says "suspicious" and not "phishing" because most of the data is labeled as spam, not phishing specifically.

## Running it

Python 3.10+. Download the data first, see [data/README.md](data/README.md).

```bash
pip install -r requirements.txt
pytest
python scripts/inspect_data.py
python scripts/evaluate.py       # takes around 5 min
python scripts/export_model.py
```

## TODO

- [ ] add newer phishing emails
- [ ] only keep words that appear in more than one collection
- [ ] check the links too, not just the text

## Data

[Phishing Email Curated Datasets](https://zenodo.org/records/8339691) (CC BY 4.0), from these papers:

- A. I. Champa, M. F. Rabbi, M. F. Zibran, "Why phishing emails escape detection: A closer look at the failure points", ISDFS 2024
- A. I. Champa, M. F. Rabbi, M. F. Zibran, "Curated datasets and feature analysis for phishing email detection with machine learning", ICMI 2024
