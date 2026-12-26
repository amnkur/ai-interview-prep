# AI Interview Preparation in 30 Days

The code and question sheets for the Code Tech video series. There's one folder for each free lesson on YouTube (days 1 to 4), added when its video comes out.

| Day | Topic | Lab | Questions with answers |
|---|---|---|---|
| 1 | Data leakage | [coin_leak.py](day01/coin_leak.py) | [Question sheet (PDF)](day01/Day01-question-sheet.pdf) |
| 2 | Linear and logistic regression | [delivery_lines.py](day02/delivery_lines.py) | [Question sheet (PDF)](day02/Day02-question-sheet.pdf) |

## Running a lab

Days 1 and 2 only need Python and NumPy.

```
pip install numpy
python day01/coin_leak.py
python day02/delivery_lines.py
```

**Day 1** takes a few seconds and prints the coin numbers you hear in the video. Try changing `PEOPLE` near the top of the file, but guess what will happen to the score before you run it.

**Day 2** usually takes under a minute and prints nine numbered steps, from a line through five deliveries to a weight that never stops growing. The comments say what each step does, why it's there, and what to look for in the numbers. When you've read them, change `GPS_NOISE` at the top from 0.1 to 1.0, and guess what will happen to the two weights in step 4 before you run it.

## Using the question sheets

The first page has only the questions, so you can answer them out loud before you see ours. Every interview question links to the public source it came from.
