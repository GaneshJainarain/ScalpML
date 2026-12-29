# Bounce, Break or Fakeout? Predicting What Price Does at Support and Resistance in MES Futures

[![tests](https://github.com/GaneshJainarain/ScalpML/actions/workflows/tests.yml/badge.svg)](https://github.com/GaneshJainarain/ScalpML/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Samples](https://img.shields.io/badge/samples-24%2C619-blue)
![Result](https://img.shields.io/badge/result-no%20edge%20found%20so%20far-lightgrey)

*Working paper, December 28, 2026. Research only: nothing here places orders, and nothing here is financial advice.*

**Traders swear by support and resistance. We recorded 24,619 touches and tested models on 13,130 they had never seen.**

- **Seven kinds of model all predict slightly better than guessing:** 41% to 43% right, against 39.0%.
- **None makes money:** all 75 versions we tried lost on average after costs.
- **How much price moves is partly predictable. Which way is not:** a network that studied every candle got direction right 50.8% of the time, and needs about 58% to cover costs.
- **Optimizing made it worse:** tuning the best model on past data took it from -$1.35 to -$3.57 per trade on new data.
- **We questioned our own labels:** 46% of "bounces" later closed through the level anyway, and seven other definitions didn't reveal an edge either.
- **Giving trades more room didn't help:** without a stop, 76% of trades won and the strategy still lost money.
- **We bought order flow too:** 16.6 million individual trades before the touches added nothing.
- **"Stronger" levels didn't bounce more,** and 18 extra indicators added nothing reliable.
- **Leakage is tested, not assumed:** scrambling the future leaves every past feature unchanged.

![Practice mode: guess the outcome, then see what happened](docs/figures/practice_demo.gif)

![Everything we tried](docs/figures/everything.png)

*Think you can beat the model? Practice mode hides the future and lets you guess. It then shows what happened, what the model predicted and what you said, and keeps score. [More about the viewer](#see-it-for-yourself).*

**Contents:** [Data](#2-data) · [Method](#3-method) · [Results](#4-results) · [Discussion](#5-discussion) · [Limitations](#6-limitations) · [Viewer](#see-it-for-yourself) · [Reproduce it](#appendix-a-reproduce-it)

## Abstract

We ask whether a model can tell, at the moment price touches a support or resistance (S/R) level, if it will bounce, break or fake out, and whether that is worth trading. From three years of 1-minute Micro E-mini S&P 500 (MES) bars we rebuilt a TradingView indicator's S/R levels in Python and recorded 24,619 touches of 6,698 levels, each described only by what was known at that minute. Tested on 13,130 later touches, seven kinds of model, from logistic regression to a neural network that reads candles in order, were right 41.1% to 42.6% of the time, and their average 43.0%, against 39.0% for always guessing "bounce". The main models' probabilities were accurate, but every model and trading rule lost money on average after costs, by $1.35 to $5.54 per trade. Adding level history, up to four hours of candles and 18 more indicators did not improve the predictions. Seven alternative definitions of the outcome did not reveal an edge either. **We find no tradable edge so far.** Order flow, meaning who was buying and selling aggressively before 8,449 of the touches, did not help either. Wider stops raised the win rate to as much as 76%, but larger losses cancelled the gain. A neural network that first studied every 5-minute candle could partly forecast how much price moves, but not which way (50.8% right, against about 58% needed to cover costs). The newest 20% of the data has not been used to score any model or strategy.

**At a glance**

| | |
|---|---|
| Market | MES, 5-minute chart, levels from 10-bar swings |
| Data | 1,060,767 one-minute bars, Dec 26, 2023 to Dec 24, 2026 |
| Samples | 24,619 touches: 19,694 for research, 4,924 sealed, 1 dropped between them |
| Inputs | 32 main features, plus 8 history, 18 extra indicator and 9 order-flow features, and up to 48 candles |
| Best accuracy | 43.0% (average of seven models), against 39.0% for guessing |
| Best main result | -$1.35 per trade after costs (random forest, 95% range -$4.43 to +$1.90) |

## 1. Introduction

Many traders buy support and sell resistance. The idea is easy to believe on a finished chart, because levels are drawn where price has already turned. The useful question is harder: *at the moment of the touch, before the outcome is known, can we tell what happens next, and does it pay after costs?*

We tested three things:

1. **Prediction:** can a model beat always guessing the most common outcome?
2. **Information:** do level strength, history, more candles or more indicators help?
3. **Profit:** does any rule make money after fees and slippage?

## 2. Data

### 2.1 Price bars

One-minute MES bars from Databento (`GLBX.MDP3`, most-traded contract). Checks in `scripts/check_data.py` found:

| Check | Result |
|---|---|
| Duplicates, missing values, impossible prices, off-tick prices | 0 |
| Time zone | UTC. Volume jumps at 09:30 New York in winter and summer |
| Median session | 1,380 minutes, a full day |
| Long gaps inside a session | 1 (about 11 hours, ending Nov 28, 2025 at 08:30) |
| Contract rolls | 12, with price jumps of 50 to 74 points |

Roll jumps are not real moves. Each is subtracted from *later* prices only, so past values never change because of a future roll. Levels are cleared at each roll.

### 2.2 How the dataset was built

![From price bars to dataset](docs/figures/dataset_pipeline.png)
***Figure 1.** From raw price bars to one row per touch.*

The code replays three years one 5-minute candle at a time, as if it were live:

1. **Find a swing.** A high or low that stands out from the 10 candles on each side. It cannot be used until those 10 later candles have closed.
2. **Draw the zone** around it and keep updating its strength as price returns.
3. **Wait for a touch:** the first minute price enters the zone from outside.
4. **Freeze what is known.** Features are calculated from data up to that minute and nothing later.
5. **Look ahead for the answer.** Only the labelling code sees the next 60 minutes.

![How one row is made](docs/figures/dataset_anatomy.png)
***Figure 2.** One real touch, step by step. Circle: the swing. Blue band: the level, drawn only from when it could be known. Grey: the 60 minutes used to decide the answer.*

This is part of the row that touch became:

| Column | Value | Meaning |
|---|---|---|
| `time_ny` | 2026-01-13 13:02 | When price touched the level |
| `side`, `level` | support, 6986.50 | The level formed at the 11:25 swing |
| `strength` | 32 | Out of 100 |
| `atr` | 6.75 | Typical 5-minute range, in points |
| `move_in_15m` | 1.41 | Price fell 1.41 ATR toward the level in 15 minutes |
| `volume_5m` | 1.27 | 1.27 times normal volume |
| `vwap_dist` | -2.26 | Price was 2.26 ATR below VWAP |
| `bias_1h_in` | -2 | The 1-hour bias was bullish, pushing away from support |
| `adr_used` | 1.05 | 105% of an average day's range already used |
| **`y_label`** | **bounce** | It reached the target, 6998.31, after 34 minutes |

**What is left out:** touches in the last hour of a session, touches whose outcome would cross a contract roll, and touches where price had already run past a target within the touch minute. A level gets no new row until its last touch is settled.

## 3. Method

### 3.1 Levels

Levels follow the TradingView indicator in `reference/`:

- **Swing:** a high or low with 10 bars on each side. It is used only after those 10 later bars have closed.
- **Zone:** the swing price ± 0.25 ATR. Swings within 0.5 ATR are merged, and at most 12 zones are kept.
- **Strength (0-100):** bounces, volume at those bounces, rejections and nearby reference prices, fading with age.

### 3.2 Labels

ATR and the zone are frozen at the touch. Whichever happens first within 60 minutes decides the label:

| Label | Rule |
|---|---|
| **Bounce** | Moves 1.5 ATR away from the zone before a 5-minute close through it |
| **Break** | Closes through, then continues 1.5 ATR |
| **Fakeout** | Closes through, then a 5-minute bar closes back inside |
| **Nothing** | None of these |

![One example of each outcome](docs/figures/1_outcomes.png)
***Figure 3.** One randomly drawn touch per label. Blue band: the level. Blue line: the touch. Dotted line: when the outcome was decided. Grey: the 60-minute window. Green candles close up, red ones close down.*

### 3.3 Features

The main model sees 32 features and whether the level is support or resistance.

| Group | Count | Features |
|---|---|---|
| Level | 8 | Strength, bounces, rejections, tests, recent tests, times broken, age, time since last touch |
| Price position | 1 | Depth in the zone |
| Approach | 6 | Move into the level and efficiency over 5, 15 and 60 minutes |
| Volume | 2 | Last 5 minutes, touch minute |
| Wicks | 2 | Touch minute, last 3 candles |
| Market type | 4 | Type, trend into the level, warning, range against normal |
| VWAP and bias | 2 | Distance from VWAP, 1-hour bias |
| Time and volatility | 4 | Minute of day, regular hours or not, average daily range used, ATR |
| Range | 3 | Width, position in it, time in it |

Optional groups, tested separately:

| Group | Count | Features |
|---|---|---|
| Level history | 8 | How earlier touches of the same level ended, and how long ago |
| Trend and momentum | 7 | Distance to 5-minute and 1-hour EMA 20 and 50, RSI, MACD, ADX |
| Volume detail | 4 | Volume for the time of day, estimated pressure, volume profile (2) |
| Key prices | 7 | VWAP at the level, VWAP bands and slope, prior-day high and low, today's high and low |
| Candles | up to 48 | Open, high, low, close and volume of each 5-minute candle before the touch |

### 3.4 Models and testing

- **Models:** logistic regression and LightGBM are the main models. Five others are compared in section 4.3, and a pre-trained neural network in section 4.9. Settings were fixed before seeing results on market data, and not tuned.
- **Walk-forward:** six rounds. Each trains on the past and tests on the next block, from Oct 22, 2024 to May 20, 2026.
- **Purging:** training touches whose outcome overlaps the test period are dropped.
- **Sealed data:** the newest 20% (from May 20, 2026) is kept for one final test.
- **Uncertainty:** 95% ranges resample whole days, because touches on the same day are related.

![Walk-forward splits](docs/figures/dataset_splits.png)
***Figure 4.** Grey: training. Blue: testing on touches the model has not seen. Hatched: sealed.*

### 3.5 Costs

One MES contract, $0.90 in fees per side, and 1 or 2 ticks ($1.25 each) of slippage per side. A round trip costs **$4.30** at 1 tick and **$6.80** at 2 ticks. If a stop and target fall in the same minute, the stop is assumed to hit first. Only one position is open at a time.

### 3.6 Safeguards

74 automated tests pass. The main ones:

- Replacing all data after a touch with nonsense leaves every earlier feature unchanged.
- The same check *does* change the labels, so it would catch a real leak.
- Swing levels never appear before their 10th later bar.
- Labels and trade fills match hand-made examples for both support and resistance.

Three separate checks supported the setup. Turning prices upside down swapped the support and resistance results exactly (a one-off check). Given the true answers in advance, the backtest made $25.83 per trade, so it can find an edge when one exists. Trades moved to random days gave a baseline for luck.

## 4. Results

### 4.1 What happens at a level

![Outcome shares and bounce rate by strength](docs/figures/2_outcome_shares.png)
***Figure 5.** Left: outcomes in the research data. Right: bounce rate by level strength.*

- Bounces are the most common outcome at 39.0%, followed by fakeouts (28.4%), breaks (26.2%) and nothing (6.4%).
- **Stronger levels did not bounce more.** Levels scoring 60+ bounced 37.1% of the time (95% range 34.3% to 40.0%), against 39.6% for those under 20.
- Support bounced more often than resistance (41.0% against 37.0%).

![Outcomes by hour](docs/figures/dataset_by_hour.png)
***Figure 6.** Outcomes by New York hour. Dashed: the average. Grey: 09:00 to 16:00.*

- **Time of day matters most for whether anything happens.** In the 18:00 hour, 24.6% of touches go nowhere. In the 09:00 hour, almost none do (0.1%).

![Outcomes by market type, and time to outcome](docs/figures/dataset_market_speed.png)
***Figure 7.** Left: outcomes by the indicator's market type. Right: how long outcomes take, leaving out "nothing".*

- **Market type changes little.** The bounce rate stays between 37.6% and 41.5% in all five types.
- **Outcomes come quickly.** Half of all bounces, breaks and fakeouts are decided within 14 minutes.

### 4.2 Prediction

| Method | Accuracy | Gain over guessing (95% range) | Log loss (lower is better) |
|---|---|---|---|
| Always guess "bounce" | 39.0% | | 1.2579 |
| Price position only | 41.6% | +2.6% (+1.9% to +3.2%) | 1.2223 |
| Logistic regression | **42.5%** | +3.4% (+2.5% to +4.3%) | 1.1866 |
| LightGBM | 42.2% | +3.1% (+2.2% to +4.1%) | **1.1838** |

![Calibration of LightGBM](docs/figures/3_calibration.png)
***Figure 8.** LightGBM's probabilities against what happened. Points on the dashed line are perfectly honest.*

The models beat guessing, and their probabilities can be trusted: the average miss is about 1 percentage point. But most of the accuracy gain comes from one simple fact, **how far price already is from each target**. When choosing only between bounce and break, the full models were no better than price position alone (AUC 0.644 and 0.638 against 0.654, where 0.5 is a coin flip). Their extra skill is mainly in spotting quiet periods when nothing will happen (0.762 and 0.793 against 0.565).

![Most used features](docs/figures/5_importance.png)
***Figure 9.** The 12 features LightGBM uses most. Level strength ranks 16th of 36 inputs.*

### 4.3 Other kinds of model

If the limit were the choice of model, very different ones should give different answers. They do not.

| Model | Accuracy (95% range) | Log loss | Trades | $ per trade after costs (95% range) |
|---|---|---|---|---|
| Logistic regression | 42.5% (41.6% to 43.4%) | 1.1866 | 1,421 | -4.59 (-7.79 to -1.36) |
| LightGBM | 42.2% (41.3% to 43.0%) | 1.1838 | 2,267 | -3.52 (-5.63 to -1.47) |
| Random forest | 42.6% (41.7% to 43.5%) | 1.1872 | 1,863 | **-1.35** (-4.43 to +1.90) |
| Extra trees | 42.1% (41.2% to 43.0%) | 1.2039 | 2,738 | -3.28 (-4.96 to -1.55) |
| Nearest neighbors | 41.1% (40.2% to 42.0%) | 1.2172 | 3,376 | -3.14 (-4.49 to -1.71) |
| Neural network | 42.5% (41.6% to 43.4%) | 1.1870 | 1,749 | -2.63 (-5.00 to -0.24) |
| GRU on 24 candles | 42.6% (41.8% to 43.5%) | **1.1830** | 1,756 | -4.53 (-7.23 to -1.83) |
| Average of all seven | **43.0%** (42.1% to 43.9%) | 1.1831 | 1,749 | -3.83 (-6.26 to -1.43) |

![Accuracy and profit by model](docs/figures/results_models.png)
***Figure 10.** Every model on the same 13,130 touches.*

- **All land within two points of each other.** That suggests the limit is the information in the data, not the model.
- **The GRU reads two hours of candles in order and still gains nothing reliable** over LightGBM (+0.0008 log loss, range -0.0032 to +0.0049). It can learn from order: in a made-up puzzle that depends on it, it is right over 90% of the time.
- **Random forest lost least, but its range includes both losses and gains.** With eight tries, one should look better by luck, so this is not evidence of an edge.
- **Agreement helps a little.** All seven agree on 52% of touches, and are then right 48.7% of the time.

### 4.4 More information

LightGBM on the same 13,130 touches. Improvement is the drop in log loss compared with the main features, so above zero is better.

| Inputs | Accuracy | Improvement (95% range) | $ per trade after costs |
|---|---|---|---|
| Main features | 42.2% | | -3.52 |
| + level history | 42.3% | +0.0002 (-0.0011 to +0.0016) | -4.37 |
| + history + 6 candles | 42.0% | -0.0005 (-0.0028 to +0.0018) | -4.67 |
| + history + 12 candles | 42.0% | -0.0030 (-0.0057 to -0.0003) | -5.25 |
| + history + 24 candles | 41.8% | -0.0022 (-0.0051 to +0.0007) | -3.43 |
| + history + 48 candles | 42.2% | -0.0027 (-0.0058 to +0.0004) | -4.26 |
| + EMAs, RSI, MACD, ADX | 41.9% | +0.0009 (-0.0009 to +0.0028) | -3.66 |
| + volume detail | 42.1% | -0.0005 (-0.0021 to +0.0012) | -3.50 |
| + key prices | 42.1% | +0.0007 (-0.0011 to +0.0025) | -3.63 |
| + all 18 indicators | 42.2% | -0.0007 (-0.0030 to +0.0017) | -3.32 |

![Effect of more inputs](docs/figures/results_inputs.png)
***Figure 11.** The same results with their 95% ranges.*

**None gives a reliable improvement.** Logistic regression showed the same pattern.

### 4.5 Profit

![Profit per trade by strategy](docs/figures/4_profit.png)
***Figure 12.** Dollars per trade for the five main strategies.*

| Strategy | Trades | Win rate | Before costs | After costs, 1 tick (95% range) | 2 ticks |
|---|---|---|---|---|---|
| Trade every bounce at the touch | 10,115 | 40% | -$0.01 | **-$4.31** (-5.02 to -3.62) | -$6.81 |
| Trade every break at the touch | 8,923 | 43% | +$0.45 | **-$3.85** (-4.78 to -2.91) | -$6.35 |
| LightGBM picks | 2,267 | 39% | +$0.78 | **-$3.52** (-5.63 to -1.47) | -$6.02 |
| Wait for a rejection candle | 1,747 | 48% | -$1.24 | **-$5.54** (-7.10 to -3.94) | -$8.04 |
| Bounce, then ride to the next zone | 1,270 | 32% | -$0.72 | **-$5.02** (-7.57 to -2.42) | -$7.52 |

![Running profit by strategy](docs/figures/results_running.png)
***Figure 13.** Running total for each strategy. Grey: before costs. Blue: after costs. The scales differ between panels.*

- **Before costs, the results are close to zero.** Costs then turn them into steady losses.
- **Rejection candles were no better than chance.** The same trades on random days made -$0.23 before costs, against -$1.24.
- **Riding from zone to zone was no better either.** Price reached the next zone in 28.3% of finished trades. Luck alone would give 30.4% for those distances.
- **Some small groups looked positive,** such as zone-to-zone trades in 2026 (+$2.18, 148 trades). Their 95% ranges all include losses, and with this many groups a few should look good by luck.

### 4.6 Are the labels too rigid?

While reviewing individual charts, the author noticed a problem: *price often moves a little in one direction, earns the "bounce" label, and then turns around and goes the other way.* Is a fixed 1.5 ATR target too rigid to describe what really happens? If so, the models may be learning the wrong thing. We checked in two steps.

![A bounce that did not hold](docs/figures/labels_example.png)
***Figure 14.** The problem in one randomly drawn example, a resistance touch on January 23, 2024. Price fell to the bounce target 14 minutes after the touch, then closed above the level 95 minutes later.*

**Step 1: what happens after the label?** We followed 18,607 touches for two hours, past the moment each label was given.

| Label | What happened later within the two hours |
|---|---|
| Bounce | 46% closed through the level anyway |
| Break | 46% closed back on the original side |
| Fakeout | 78% closed through the level again |

**The concern was justified.** "Bounce" means that price *moved 1.5 ATR away first*, not that *the level held*. Even so, the label is not empty: two hours after the touch, price was still on the original side for 69% of bounces, against 28% of breaks. Fakeouts were close to a coin flip (49% original side, 44% broken side).

**Step 2: do other definitions work better?** We fixed seven alternatives in advance and tested LightGBM on each. Compare each model only with the guess on its own line, because every definition has a different "most common" answer.

| Definition | Guess | Model | $ per trade after costs (95% range) |
|---|---|---|---|
| Current: 1.5 ATR within 60 minutes | 39.0% | 42.0% | -3.51 (-5.81 to -1.25) |
| Smaller move: 1 ATR | 50.2% | 51.8% | -4.14 (-5.95 to -2.46) |
| Bigger move: 2.5 ATR within 2 hours | 44.5% | 46.1% | -3.33 (-6.46 to -0.14) |
| Much bigger move: 4 ATR within 4 hours | 58.1% | 58.0% | -1.74 (-5.96 to +2.45) |
| A break must clear the zone by 0.25 ATR | 43.3% | 44.7% | -2.96 (-5.40 to -0.44) |
| A fakeout must return all the way | 39.0% | 41.9% | -2.10 (-4.41 to +0.22) |
| No target: where is price after 60 minutes? | 50.5% | **50.4%** | -3.57 (-5.66 to -1.26) |
| No target: where is price after 2 hours? | 50.8% | **51.0%** | -4.82 (-7.23 to -2.47) |

![Where price ended up, and profit by definition](docs/figures/labels_check.png)
***Figure 15.** Left: where price was two hours after the touch, for each label. Right: profit under each definition, with 95% ranges.*

**What we learned:**

- **Changing the definition did not create an edge.** All eight lose money on average. Two have ranges that reach above zero, which is not surprising with eight tries.
- **The last two rows matter most.** They have no target to be too rigid about. They simply ask whether the level held, and there the model is no better than guessing.
- **This explains the 42%.** The models can partly tell which line price reaches *first*, mainly because they can see which one is closer. They cannot tell whether the level will *hold*.

We kept the original labels, because no alternative was clearly better. The order-flow test in section 4.7 asks both questions: which line is reached first, and whether the level holds.

### 4.7 Order flow

Price bars show where price went, not who pushed it there. We therefore bought every individual trade from the five minutes before 8,449 touches (May 2025 to May 2026): 16.6 million trades and 52.5 million contracts, which match the volume in our price bars exactly. Each trade shows whether an impatient buyer or an impatient seller caused it.

Nine measures were fixed in advance, in four groups:

| Group | Question |
|---|---|
| Aggression (3) | Are buyers or sellers pushing price into the level: over five minutes, the last minute, and inside the zone? |
| Absorption (2) | Is there a hard push that price does not follow? How much trades inside the zone? |
| Large trades (2) | Which side are trades of 10+ contracts on, and how large is their share? |
| Speed (2) | Does trading speed up in the last minute, or the last ten seconds? |

The same models were tested with and without them, on the same touches, for the original labels and for the simpler question from section 4.6: *did the level hold?*

| Question | Model | Guess | Without order flow | With order flow | Improvement (95% range) | $ per trade with order flow |
|---|---|---|---|---|---|---|
| Which line first | Logistic | 38.6% | 42.8% | 41.8% | -0.0024 (-0.0050 to +0.0000) | -3.26 |
| Which line first | LightGBM | 38.6% | 41.5% | 40.5% | -0.0023 (-0.0061 to +0.0015) | -5.70 |
| Held after 60 minutes | Logistic | 50.3% | 51.2% | 50.7% | -0.0017 (-0.0033 to -0.0001) | -5.78 |
| Held after 60 minutes | LightGBM | 50.3% | 49.8% | 50.4% | +0.0005 (-0.0026 to +0.0033) | -4.58 |
| Held after 2 hours | Logistic | 50.2% | 53.2% | 52.7% | -0.0011 (-0.0026 to +0.0002) | -5.62 |
| Held after 2 hours | LightGBM | 50.2% | 50.6% | 50.2% | -0.0025 (-0.0055 to +0.0009) | -4.86 |

![Order flow results](docs/figures/order_flow.png)
***Figure 16.** Left: change from adding order flow, with 95% ranges. Right: how often the level held for 60 minutes, from the weakest to the strongest fifth of four measures. Dashed: the average.*

- **Order flow did not help.** No improvement is reliably above zero, and every version lost money after costs.
- **Absorption, the classic sign of a level holding, showed nothing.** Levels held 49.0% of the time in the weakest fifth and 48.2% in the strongest.
- **A few measures show small patterns on their own.** For example, levels held 54.7% of the time with the least trading inside the zone, and 46.0% with the most. This probably reflects how deep price already was in the zone, and it did not improve the models.
- **One year is a smaller sample.** With 5,633 test touches, a weak effect could be missed. An effect strong enough to cover costs would probably have shown up.

This tests order flow only up to the touch. It says nothing about the order book, or about trading after the touch.

### 4.8 What if a prediction gets more room to be wrong?

The author raised a second question from reading charts: *sometimes the decision looks wrong for a short while, but then price goes the way that was predicted.* The viewer screenshot in this paper is one such case. On January 28, 2025 the model expected a bounce at support, price broke through and the prediction was marked wrong. Price then turned and rose about 50 points. If this happens often, a wider stop might turn losing predictions into winning ones.

![Four examples](docs/figures/more_room_examples.png)
***Figure 17.** Four randomly drawn predictions that were wrong at first. Top: two that came right later. Bottom: two that did not. Blue line: the touch. Blue band: the level. "Wrong" is 1 ATR against the prediction, "right" is 1.5 ATR in its favor.*

**Step 1: does it come right more often than chance?** We followed LightGBM's 13,130 unseen predictions for up to four hours. "Wrong first" means price moved 1 ATR against the prediction before moving 1 ATR in its favor. "Right later" means it then moved 1.5 ATR in the predicted direction. As a control, we did the same for the *exact opposite* of every prediction.

| What happened | Model's prediction | The opposite |
|---|---|---|
| Right first | 49.5% | 49.9% |
| Wrong first, right later | 29.4% | 28.8% |
| Wrong first, stayed wrong | 21.0% | 21.1% |

**The observation is correct: predictions that started wrong came right 58.4% of the time. But so did 57.8% of the opposite ones.** Over four hours, price usually moves far enough both ways to make almost any prediction look right at some point. The recoveries are normal back-and-forth, not a sign that the model was right early. Its surest 20% of predictions did no better (62.1% against 64.0% for the opposite).

**Step 2: does a wider stop make money?** All rows use a 1.5 ATR target and a four-hour limit.

| Stop | Trades | Win rate | Average win | Average loss | $ per trade after costs (95% range) |
|---|---|---|---|---|---|
| 1 ATR | 10,174 | 40% | +$33.14 | -$22.33 | -4.48 (-5.16 to -3.79) |
| 2 ATR | 7,811 | 57% | +$33.03 | -$43.49 | -4.05 (-5.03 to -3.07) |
| 3 ATR | 6,322 | 65% | +$32.87 | -$61.56 | -4.56 (-5.79 to -3.27) |
| 5 ATR | 5,009 | 73% | +$32.36 | -$82.81 | -3.30 (-5.05 to -1.51) |
| No stop | 4,138 | 76% | +$30.99 | -$99.69 | -4.45 (-6.94 to -1.84) |

![Wider stops](docs/figures/more_room_stops.png)
***Figure 18.** As the stop widens, the win rate rises, the average loss grows with it, and the result stays negative.*

**What we learned:**

- **More room means more wins and bigger losses.** The two cancel out, leaving about zero before costs and a loss after them.
- **A high win rate is not an edge.** With no stop, three out of four trades won, and the strategy still lost money. The average loss was about three times the average win.
- **This can fool a trader.** Holding losers until they come back feels like skill and can produce a good few weeks, until the large losses arrive.
- **Nothing else rescued it.** A 3 ATR target and the surest 20% of predictions also lost money with every stop.

Holding overnight and adding to losing trades were not tested.

### 4.9 A neural network that studies every candle first

A neural network usually needs far more examples than a few thousand touches. So we gave one more to learn from, in two stages:

1. **Study all candles.** Before each test period, a network read the 5-minute candles up to that point (212,208 in the full dataset) and learned to forecast the next hour from the last four: which way price moves 1.5 ATR first, and how far it rises and falls. No levels were involved.
2. **Learn the touches.** The same network was then trained on touches, for both questions: which line is reached first, and does the level hold?

The design was fixed in advance. Three random starts were averaged in each of the six rounds, and an identical network *without* stage 1 served as the comparison.

**Stage 1: what can candles tell us at all?** Tested on 105,937 candles the network had not seen:

![How much and which way](docs/figures/network_forecasts.png)
***Figure 19.** The network's forecasts in ten equal groups. Left: when it expects more movement, more movement follows. Right: when it leans up or down, price barely agrees.*

- **How much price will move is partly predictable.** In the hours it expected to be quietest, price covered 2.8 ATR. In those it expected to be busiest, 4.8 ATR (correlation 0.35).
- **Which way it will move is almost a coin flip.** It was right 50.8% of the time (95% range 50.1% to 51.5%), against 49.3% for always guessing "up". Its surest 10% reached 52.5%.

![Distance from break-even](docs/figures/network_direction.png)
***Figure 20.** With an equal target and stop of 1.5 ATR, a trade must be right about 58.3% of the time to cover fees and slippage.*

**Stage 2: does it help at the levels?**

| Question | Model | Guess | Accuracy (95% range) | $ per trade after costs (95% range) |
|---|---|---|---|---|
| Which line first | LightGBM | 39.0% | 42.2% (41.3% to 43.0%) | -3.52 (-5.63 to -1.47) |
| Which line first | Network, not pre-trained | 39.0% | 42.7% (41.8% to 43.7%) | -3.16 (-5.85 to -0.59) |
| Which line first | Network, pre-trained | 39.0% | 42.7% (41.8% to 43.6%) | -3.78 (-6.53 to -0.92) |
| Held after 60 minutes | LightGBM | 50.5% | 50.4% (49.5% to 51.4%) | -4.19 (-6.31 to -2.02) |
| Held after 60 minutes | Network, not pre-trained | 50.5% | 51.2% (50.2% to 52.2%) | -3.68 (-5.96 to -1.30) |
| Held after 60 minutes | Network, pre-trained | 50.5% | **51.5%** (50.5% to 52.5%) | -3.65 (-5.94 to -1.23) |

![Accuracy at the levels](docs/figures/network_touches.png)
***Figure 21.** Accuracy on 13,130 unseen touches, with 95% ranges.*

- **Studying every candle first did not create an edge.** On the first question it changed nothing.
- **On whether a level holds, it was slightly better than LightGBM.** Its probabilities were reliably better (log loss +0.0062, range +0.0036 to +0.0088), but it was right only 1 point more often than guessing. That is far too little to trade.
- **The useful skill is movement, not direction.** It cannot tell a trader which side to take. It might help with avoiding dead periods or setting target sizes, which we have not tested.

### 4.10 Everything together

![Everything we tried](docs/figures/everything.png)
***Figure 22.** 75 versions: the four simple rules, plus everything tested in sections 4.3 to 4.9. Each dot is the average result per trade after costs.*

Rules, models, inputs, label definitions, order flow, stops and pre-training all end in the same place. The best single version, a random forest, lost $1.35 per trade. If there were a strong edge in these levels, at least one of these very different approaches should have come close to it.

### 4.11 Can we optimize the best model?

The random forest came closest to breaking even, so the natural next step is to tune it. The danger is that tuning until a test looks good only fits that test. We therefore tuned it the way a trader would have to: in each of the six rounds, settings were chosen using **past data only**, then used on the next, unseen block. The 32 combinations (eight forest settings and four levels of pickiness about which trades to take) were fixed in advance.

![Past results did not carry over](docs/figures/optimize_forest.png)
***Figure 23.** The settings chosen in each round: how they did on past data (hollow) and then on unseen data (filled).*

| Version | Trades | $ per trade after costs (95% range) |
|---|---|---|
| Original settings | 1,863 | -1.35 (-4.43 to +1.90) |
| Optimized on past data | 1,468 | **-3.57** (-6.72 to -0.22) |
| Best settings picked in hindsight | 417 | +1.20 (-7.53 to +10.64) |

- **Optimizing made it worse.** Four of the six choices looked profitable on past data. Three of those four then lost money.
- **A good past did not predict a good future.** The average correlation between past and unseen results was -0.13.
- **The last row is a warning, not a result.** Of the 20 combinations with enough trades to judge, exactly one was profitable. Nothing available beforehand would have pointed to it. Reporting only that row would have turned this study into a false success.

## 5. Discussion

**Why is a better-than-guessing model not profitable?** It is most confident when price has already moved toward a target. It is often right, but little of the move is left to earn. Among its most confident bounce calls in regular hours, a version with history and 24 candles was right 66% of the time, and still lost money overall.

**Were we asking the wrong question?** Partly. Section 4.6 shows that a "bounce" often does not last. But asking directly whether the level holds gave the models nothing to work with, so the labels are not what hides an edge.

**Why did more indicators not help?** EMAs, RSI, MACD, VWAP and volume profile are all calculated from the same price and volume. They describe that information again and add little that is new. Order flow *is* new information, but by the time price touches the level it did not tell us what comes next.

**What about real trading results?** A good short run is weak evidence. Drawing two weeks of trades (2 a day) from the losing rejection-candle rule still gave a profit 22% of the time (one-off simulation). Proving a real edge of $5 per trade would take around 330 trades.

## 6. Limitations

- **One market, three years.** Results may differ elsewhere or in other conditions.
- **Fixed rules, not a trader's judgment.** Choosing trades, managing exits and reading news are not tested. The indicator's daily-bias filter, news pauses, pullback entries and trade grades are not included.
- **Levels were not compared with the live TradingView chart,** so small differences are possible.
- **Many versions were tried on the same period,** around 110. Any future winner needs the sealed data to confirm it.
- **The sealed data is not perfectly untouched.** Overall outcome counts and a few label-check plots included it. No model or strategy has been trained, chosen or scored on it.
- **Touches overlap.** About a third begin before the previous one is settled, so there is less independent evidence than the count suggests.

## 7. Next steps

1. **Real trades.** Comparing the trader's own NinjaTrader fills with these rules, to see what judgment adds.
2. **Final test.** The sealed 20% will be used once, and only for an idea that already makes money here.

## 8. Conclusion

At the moment of a touch, the outcome is slightly predictable, but not in a way that pays. Trading S/R touches by fixed rules came out near zero before costs and clearly negative after them. Level strength, history, more candles, more indicators and other kinds of model did not change that, and neither did other definitions of the outcome, order flow, wider stops or a network trained on every candle. Optimizing the best model made it worse. On this evidence, these rules should not be traded with real money.

---

## See it for yourself

![Explore mode: what happened and what the model predicted](docs/figures/explore.png)

The viewer is one page that works offline. Above every chart it says plainly **what happened**, **what the model predicted**, how sure it was, and whether it was right.

- **Explore:** filter the 19,694 research touches by outcome, level, market type, hours, strength, date, or whether the model was right. S/R zones are drawn as they stood at the touch: red for resistance, green for support, darker when stronger.
- **Practice:** everything after the touch is hidden until you guess. Your score is kept next to the model's and next to always saying "bounce".

Every prediction shown was made on touches the model had not seen. Touches used only for training say "No prediction", and the sealed 20% is left out. The page contains licensed price data, so it is not in this repo. Build it with your own data using `python -m scripts.build_viewer`.

## Appendix A: Reproduce it

Price data is not included, because it is licensed. You need your own [Databento](https://databento.com) key, and the download script shows the cost before buying anything. The tests run without any data.

Run from this folder. Raw output of every experiment is in `docs/results/`.

    python3.12 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt

    python -m scripts.download_mes        # price bars. Asks for the API key, shows the cost, waits for "yes"
    python -m scripts.check_data          # section 2.1
    python -m scripts.build_touches       # touches.csv, level_history.csv, candles.npy
    python -m scripts.plot_touches 2      # 20 random touches, for checking labels by eye
    pytest                                # section 3.6

    python -m scripts.train_model         # sections 4.2 and 4.5
    python -m scripts.compare_candles     # section 4.4
    python -m scripts.compare_indicators  # section 4.4
    pip install torch                     # only for the next line
    python -m scripts.compare_models      # section 4.3
    python -m scripts.test_rejection      # section 4.5
    python -m scripts.test_open_space     # section 4.5
    python -m scripts.compare_labels      # section 4.6
    python -m scripts.test_order_flow     # section 4.7, after download_trades
    python -m scripts.test_more_room      # section 4.8
    python -m scripts.test_pretrained     # section 4.9, about 8 minutes, needs torch
    python -m scripts.optimize_forest     # section 4.11
    python -m scripts.make_figures        # all figures

    python -m scripts.build_viewer        # data/viewer.html: browse touches, or practise against the model
    python -m scripts.case_studies 2      # charts of single guesses
    python -m scripts.check_costs         # price more data, downloads nothing
    python -m scripts.download_trades     # order flow before each touch. Shows the cost first, stops near $30

`train_model --final` opens the sealed 20%. Use it once, when everything is decided.
After changing `scalpml/config.py`, run `build_touches` again first.

## Appendix B: Project layout

| Path | What it holds |
|---|---|
| `scalpml/config.py` | Every adjustable number |
| `scalpml/bars.py` | Load bars, remove roll jumps, build bigger bars |
| `scalpml/indicators.py` | ATR, VWAP, bias, market type and the extra indicators |
| `scalpml/levels.py` | S/R zones and their strength |
| `scalpml/touches.py` | Walk through time and record each touch |
| `scalpml/features.py`, `candles.py` | What was known at the touch |
| `scalpml/orderflow.py` | Who was aggressive before the touch |
| `scalpml/labels.py` | What happened next (looks ahead on purpose) |
| `scalpml/model.py` | Time splits, models and probability checks |
| `scalpml/zoo.py`, `pretrain.py` | The extra models, and the network that studies every candle |
| `scalpml/backtest.py`, `rejection.py` | Pretend trades with costs (look ahead on purpose) |
| `scalpml/experiment.py` | Compare models that see different inputs |
| `scripts/`, `tests/` | Commands to run, and the automated checks |
| `reference/` | The TradingView indicator |
| `docs/` | Figures and raw results |
| `data/`, `plots/` | Not in git |

## Appendix C: Columns in `touches.csv`

69 columns: 9 that identify the touch (`time_ny`, `level_id`, `side`, `level`, `price` and so on), 32 main features, 8 history features (`hist_`), 18 extra indicators (`x_`) and 2 answers (`y_`).

- **`y_` columns are the future.** Never use them as features.
- Most distances are in ATRs. For columns ending in `_in` or starting with `move_in`, positive means pushing into the level.
- The file includes the sealed period. Do not study results from May 20, 2026 onward.

## License

The code and paper are under the [MIT license](LICENSE): use them freely, and keep the copyright notice. The TradingView indicator in `reference/` is not included and stays all rights reserved.
