# Protocol

Written on 26 December 2026, before any forecast was fitted or scored. Only the coverage and dates of the
source tables had been looked at.

## Question
In which European countries is unemployment among people under 25 about to jump?

## Sources (Eurostat, not seasonally adjusted)
- `une_rt_m`: monthly unemployment rate, under 25 and 25 to 74.
- `ei_bsco_m`: households' unemployment expectations for the next 12 months (EU consumer survey).
- `ei_bssi_m_r2`: industrial confidence indicator (EU business survey). See the change note at the end.

## Countries
All EU members, and any candidate country with both the unemployment and the survey series.

## Event
Compare the average youth unemployment rate in the six months ending at month t with the six months ending
at t+12. The event, a jump, is a rise of 2.0 percentage points or more. Comparing the same calendar months
removes the seasonal pattern without using seasonally adjusted data, which are revised with hindsight.

## Predictors, using data for month t and earlier only
1. Youth rate, six-month average.
2. Change in that average from a year earlier.
3. Change from a year earlier in the adult rate, three-month average.
4. Households' unemployment expectations, three-month average, in standard deviations from the country's own
   past mean (past data only, at least 36 months).
5. Change from a year earlier in those expectations, three-month average.
6. Industrial confidence, three-month average, in standard deviations from the country's own past mean.
7. Change from a year earlier in industrial confidence, three-month average.
8. Share of countries whose youth rate (predictor 2) is up by 1 point or more.

## Models compared
- A. Base rate in the training data.
- B. Predictors 1 and 2 only: what an observer of youth unemployment already sees.
- C. Logistic regression on all eight, ridge penalty 1.0 on standardised predictors.

## Test
Forecast months January 2006 to the last month with a known outcome. Refitted every January. Training uses
only forecast months at least 13 months earlier, so every training outcome was already published.
Measures: area under the ROC curve, average precision, Brier score. Months within a year and countries hit by
the same shock are not independent, so uncertainty is 1,000 bootstrap draws of whole forecast years. Draws of
countries are reported as well.

## Decision rule
C is published if the 95% interval, from draws of years, for its gain over B in area under the curve lies above zero.
Otherwise B is published. If the published model does not beat A on the Brier score, the index is not released
as a forecast.

## Warning levels
High: probability of at least 0.50. Elevated: 0.25 to 0.50. Low: below 0.25.

## Robustness
Jump defined as 3 points; as a rise of 15% of the starting rate; leaving out forecast months March 2019 to
February 2020, whose outcomes include the pandemic; and leaving out countries with fewer than one million people.

## Change made before any forecast was scored
The first draft named the economic sentiment indicator for predictors 6 and 7. Eurostat publishes it only in
seasonally adjusted form. It was replaced by the industrial confidence indicator, the longest business series
available without adjustment.
