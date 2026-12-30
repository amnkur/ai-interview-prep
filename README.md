# AI Interview Preparation in 30 Days

The code and question sheets for the Code Tech video series. There's one folder for each free lesson on YouTube (days 1 to 4), added when its video comes out.

| Day | Topic | Lab | Questions with answers |
|---|---|---|---|
| 1 | Data leakage | [coin_leak.py](day01/coin_leak.py) | [Question sheet (PDF)](day01/Day01-question-sheet.pdf) |
| 2, part 1 | Linear regression | [delivery_lines.py](day02/delivery_lines.py), steps 1 to 4 | [Question sheet (PDF)](day02/Day02-question-sheet.pdf), questions 1, 2, 3 and 10 |
| 2, part 2 | Logistic regression | [delivery_lines.py](day02/delivery_lines.py), steps 5 to 8 | [Question sheet (PDF)](day02/Day02-question-sheet.pdf), questions 4 to 9 and 11 |
| 3, part 1 | Overfitting, bias and variance | [wiggly_curve.py](day03/wiggly_curve.py), steps 1 to 6 | [Question sheet (PDF)](day03/Day03-question-sheet.pdf), questions 1 to 5 |
| 3, part 2 | L1 and L2 regularization (Lasso and Ridge) | [wiggly_curve.py](day03/wiggly_curve.py), steps 7 to 11 | [Question sheet (PDF)](day03/Day03-question-sheet.pdf), questions 6 to 11 |
| 4, part 1 | Precision, recall and F1 score | [honest_metrics.py](day04/honest_metrics.py), steps 1 to 7 | [Question sheet (PDF)](day04/Day04-question-sheet.pdf), questions 1 to 7 |

Days 2, 3 and 4 have two videos each (part 2 of day 4 isn't out yet), and each day shares one lab file and one question sheet.

## Running a lab

The labs only need Python and NumPy.

```
pip install numpy
python day01/coin_leak.py
python day02/delivery_lines.py
python day03/wiggly_curve.py
python day04/honest_metrics.py
```

**Day 1** takes a few seconds and prints the coin numbers you hear in the video. Try changing `PEOPLE` near the top of the file, but guess what will happen to the score before you run it.

**Day 2** usually takes under a minute and prints nine numbered steps, from a line through five deliveries to a weight that never stops growing. The comments say what each step does, why it's there, and what to look for in the numbers. When you've read them, change `GPS_NOISE` at the top from 0.1 to 1.0, and guess what will happen to the two weights in step 4 before you run it.

**Day 3** prints eleven steps on the same deliveries: first a bendy curve that gets zero misses on its five trips and predicts minus 42 minutes at 8 km, then L2 and L1 prices on the weights, and finally choosing the price rate on hidden weeks. In step 11, try changing the L1 price from 20 to 15 and check both the hidden-week score and the 8 km prediction.

**Day 4** takes a few seconds and prints twelve steps, most of them on one board of 100 made-up scans. It starts with an unplugged detector that gets 96% accuracy and finds nobody, then builds recall, precision and F1. Steps 8 to 12 are for part 2. Try moving the fourth sick person by changing `SICK_AT` at the top, and guess which line F1 will choose before you run it.

## Using the question sheets

The first page has only the questions, so you can answer them out loud before you see ours. Every interview question links to the public source it came from.
