#import "utils.typ": *
// #show: XXX: text(red, "XXX")
#show: conf

//////////////////////
//////////////////////
//////// BODY ////////
//////////////////////
//////////////////////

// Strict maximum of 3 pages (aim for 2.5-3), single spaced, including "Table 1" and at least 1 figure; references and the appendix do not count. Use a formal scientific writing style.
// The old midterm report is saved in main_midterm.typ.

// Red bulleted list of the requirements a section must satisfy (delete each before submitting)
#let req(..items) = text(red, list(..items.pos()))

#set page(columns: 2)


#place(top + center, scope: "parent", float: true)[
  *#text(red)[Title]* \
  #text(
    .7em,
  )[Christian Anderson, #today.display("[day] [month repr:long] [year]")#link("https://github.com/canderson318/BIOS611_final", image("github.svg", height: .9em))]
  #align(left)[
    #set text(size: 9pt)
    #underline[*Abstract.*]
    #req(
      "~0.2 page",
      "Describes the problem, the data, and the result(s)",
      "Structured: Background, Methods, Results, Conclusions",
      "Formal scientific writing style, not informal or casual",
    )
    // #underline[*Keywords.*]
  ]
]

= Introduction
// #req(
//   "~0.5 page",
//   "Brief background of the project/data",
//   "Why the question matters (motivation, prior work, cite references)",
//   "Formal scientific writing style",
// )

Wearable health tracking technology has changed how we perceive our health.
Consumers are now able to continuously monitor biometrics and activities in ways people would never have imagined 20 years ago.
Once a simple stop-watch was all one used to evaluate their health and test their ability, now regular people and athletes alike utilize measures like VO2Max, stress, respiration rate, temperature, calories, steps, and most importantly heart rate, which most others are derived from.
These readouts influence a user's daily choices, but the algorithms behind them are proprietary so we don't know what specifically influences them.
Moreover, the large variety of device models developed by independent companies means these algorithms are not consistent.
Device to device, even among devices produced by the same manufacturer have large variability among their measurements.
The direct readouts are therefore only interpretable within each technology's own ecosystem, creating siloed information that becomes meaningless when comparing it between devices, companies, and algorithms.
Thus it is important to understand these readouts which are becoming more influential in our daily lives as multifactoral combination of physiology, routine, and daily choice.

Sleep has a major impact on all aspects of a person's daily life.
Thus this paper's goal is to learn which daily, actionable changes lead to good sleep.
Doing so first requires understanding what the sleep score means by looking at what it consists of.
Error compounds as estimated features are aggregated together and each feature is itself an estimate.
It is not possible to evaluate if `sleep score` is a valid metric, therefore this analysis assumes that it is as an accurate measure of sleep quality _a priori_.
Knowing which aspects of sleep the score rewards would let me prioritize them and inform decisions such as whether to exercise.

These features are numerous and correlated (n = 93, p = 130/11 (overall/sleep-related)), so the score is modeled with lasso regression, which stabilize estimates and selects a sparse set of drivers.

= Hypothesis
// #req(
//   "~0.125 page",
//   "Clearly state the one specific research question examined in the analysis",
//   "State the hypothesis (direction of the expected effect)",
//   "If longitudinal: compare two chosen time points or use a cross-sectional association",
// )
Exercise has been found to provide benefits for total sleep time, sleep onset latency and sleep efficiency, and a moderate benefit for sleep quality. @Kredlow2015-dx
#enum(
  numbering: "i",
  [_I hypothesize that FitBit's `sleep_score` can be decomposed into a set of interpretable low-level features which describe my sleep quality._],
  [_I hypothesize that physical activity will increase my overall sleep quality._],
)


= Materials and Methods
// #req(
//   "~0.25 page",
//   "Describe the study / data set and how the data were collected",
//   "Study design, whether randomization was stratified, etc.",
//   "Sample size; variables used (outcome, exposure, covariates)",
//   "Handling of missing data and any exclusions",
// )
Data was downloaded using Google's 'Google Takeout' service and harmonized to consist of day-level measurements where granular measures like per-second heart-rate were summarized by their mean, median, maximum, minimum, and standard deviation (@tab:1).
Variables were chosen by referencing a notebook created by Riley Svensson @SvenssonUnknown-yy where they reverse engineer the FitBit's sleep score using various models.
Some features used in the model were calculated from others, namely, sleep efficiency—`sleep_rate`—was calculated thus, $"time_asleep" / "total_sleep_time"$.
These features can be defined as follows:
- *hours*: time asleep, in hours.
- *rem*: REM share of sleep, as a fraction
- *deep*: deep-sleep minutes divided by minutes asleep.
- *hrbr*: percent of sleep below resting heart-rate.
- *hours_rem*, hours_deep, hours_hrbr: each absolute amount of sleep (for example, hours of REM).
- *total_sleep*: length of whole time in bed.
- *sleep_rate*: hours / total_sleep; sleep efficiency.
- *sleep_start*, sleep_end: clock hour of falling asleep and waking (start can exceed 24 after midnight).

#let t1 = json("../out/tab1.json")
#let t1-cols = ("Mean", "Median", "Standard Deviation", "95%CI", "Min/Max")
#let t1-head = ([Mean], [Median], [SD], [95% interval], [Min, Max])
#let t1-cell(v) = if type(v) == array { [#v.at(0), #v.at(1)] } else { [#v] }
#let t1-vars = t1.pairs().filter(((k, v)) => type(v) == dictionary) // summary rows
#let t1-n = t1.pairs().filter(((k, v)) => type(v) != dictionary)    // scalar counts

#figure(
  text(size: 8pt, table(
    columns: (auto, 1fr, auto, 1fr, auto, auto),
    align: (left, center, center, center, center, center),
    stroke: none,
    inset: 2pt,
    table.hline(),
    table.header([*Variable*], ..t1-head.map(h => [*#h*])),
    table.hline(),
    ..t1-vars
      .map(((k, v)) => (
        [#k.replace("Average ", "")],
        ..t1-cols.map(c => t1-cell(v.at(c))),
      ))
      .flatten(),
    table.hline(),
  )),
  caption: [Summary of nightly sleep (#t1-n.map(((k, v)) => [#k: #v]).join("; ")). Duration in minutes; start and end in clock hours.],
) <tab:1>

= Statistical Analyses
// #req(
//   "~0.25 page (analysis plan)",
//   "Describe the statistical methods used and why they are appropriate (uncorrelated data; difference as the outcome if longitudinal)",
//   "Level of significance",
//   "Resampling: bootstrap sampling distribution of at least one parameter estimate related to the question, OR a permutation-test p-value for the comparison (state the number of resamples and the seed)",
//   "Software used and version",
// )

Sleep score should not associate with many features as there are very few sleep features to begin with, but a linear model would likely find associations between every feature and the outcome.
Thus a linear regression model using the L1 penalty (Lasso) was used to identify a subset of features which explain sleep score.
This model shrinks coefficients to zero if they are not important to the model leaving behind fewer (sparse) estimates which are more robust to new data (bias vs. variance tradeoff).
Repeated K-fold cross-validation was used to identify the optimal shrinkage parameter based on the average test $R^2$ across folds.
It is unwise to perform statistical inference on Lasso estimates as they are biased by the regularization process.
Therefore, estimates were bootstrapped at a fixed shrinkage to estimate each coefficient's variability (@boot) and a permutation test was performed to determine the significance of each effect (@perm-test) .

= Results
// #req(
//   "~1.25 page",
//   "Summary of the results of the analysis",
//   "Reference every table and figure in the text",
// )
// #req(
//   "Table 1: summarizes the data included; informative title and labels; good formatting (by group if applicable)",
// )

@boot shows the bootstrapped coefficients from the lasso model.
We can shrinkage at work as each iteration the model either chooses or disregards the parameter creating a bi-modal distribution with a major region centered on zero.
Each iteration makes a 'choice' per parameter; these can be summarized by calculating the frequency each parameter was included in the model (@sel-freq).
Permuting re-running this model on a perumuted outcome (n_perm=999) identified hours below resting heart-rate (hours_hrbr) and sleep efficiency (sleep_rate; cut-off in figure) as significant predictors of sleep score.
Sleep efficiency (sleep_rate), hours below resting heart-rate (hours_hrbr), duration (hours), and sleep start time (sleep_start) had the strongest association with sleep score as they were selected most often and had consistent weights with their confidence intervals not crossing zero.

#figure(
  align(center, image("../out/lasso_coef_boot_ridgeline.pdf", width: 100%)),
  caption: [Bootstrapped lasso coefficients.],
) <boot>
#figure(
  align(center, image("../out/lasso_selection_frequency.pdf", width: 100%)),
  caption: [Lasso parameter selection frequencies (mean(coef==0)).],
)<sel-freq>
#figure(
  align(center, image("../out/lasso_volcano.pdf", width: 100%)),
  caption: [Permutation test of lasso estimates.],
)<perm-test>


// #figure(align(center, image("../out/")))
// As a comparison, an _ad hoc_ feature selection approach was used to create a reduced model.
// This model was chosen by scoring every permuted combination of the features used in the lasso model where the 'optimal' model had the lowest MSE with the fewest parameters (aka the elbow method).
// In @tab:2 we see time spent in deep sleep (hours_deep), hours below resting heart rate (hours_hrbr), and sleep efficiency (sleep_rate) are significantly related to sleep score when using a constrained model with no shrinkage.
//
// // simple model: {"Estimate": {term: b}, "SE": {...}, "t": {...}, "p": {...}, "Adjusted R2": r2}
// #let t2 = json("../out/simple_model_summary.json")
// #let t2-p(p) = if p < 0.001 { [\<0.001] } else { [#p] } // p is stored rounded to 3 decimals
// #let t2-rows = (
//   t2
//     .Estimate
//     .keys()
//     .map(k => (
//       [#k.replace("_", " ")],
//       [#t2.Estimate.at(k)],
//       [#t2.SE.at(k)],
//       [#t2.t.at(k)],
//       t2-p(t2.p.at(k)),
//     ))
// )
//
// #figure(
//   text(size: 8pt, table(
//     columns: (auto, 1fr, 1fr, 1fr, 1fr),
//     align: (left, center, center, center, center),
//     stroke: none,
//     inset: 2pt,
//     table.hline(),
//     table.header([*Term*], [*Estimate*], [*SE*], [*t*], [*p*]),
//     table.hline(),
//     ..t2-rows.flatten(),
//     table.hline(),
//   )),
//   caption: [Simple linear model: coefficient estimates, standard errors, $t$ statistics, and $p$-values. Adjusted $R^2 = #t2.at("Adjusted R2")$.],
// ) <tab:2>

To test how how these features associate with non-sleep features, the top model terms were used as the responses in a models that fit against all numeric features.
@tab:3 shows each the top three predictors for each sleep metric.
Sleep duration (hours) are higher on fridays (0.49) and lower when the daily minimum of steps is higher (-0.25).
REM duration decreases as resting heart rate increases during sleep (-0.16) and increases with a larger daily calorie burn maximum (0.13).
We saw that sleep start time was important in the first model and now we can see that Tuesdays (0.38) and days with higher max calorie burn (0.16) have a larger sleep-start, i.e. bedtime is later.
Additionally, sleep rate has a negative relationship with activity, specifically active kilocalories (-0.2) and average distance (-0.1) reduce sleep efficiency, while step-count variability increases it (0.05), albeit marginally.

// top lasso terms per response: out/top_terms.json = [{response, term, coef, median, lo, hi}, ...] (written by src/05_sleep_model.py)
#let t3 = json("../out/top_terms.json")
#let t3-num(x) = if x == 0 { [0] } else { [#calc.round(x, digits: 2)] }
#let t3-resp = t3.map(r => r.response).dedup()
#let subs = (
  ("steps_steps", "steps"),
  ("energy_burned", ""),
  ("beats_per_minute", ""),
  ("body_temperature_temperature_", ""),
  ("calories_calories", "calories"),
  ("distance_distance", "distance"),
)
#let clean-name(s) = subs.fold(s, (acc, (from, to)) => acc.replace(from, to)).replace("_", " ").trim()
#let t3-rows = (
  t3-resp
    .map(resp => {
      let rs = t3.filter(r => r.response == resp)
      rs
        .enumerate()
        .map(((i, r)) => (
          ..if i == 0 { (table.cell(rowspan: rs.len(), align: left + horizon)[#resp.replace("_", " ")],) } else { () },
          text(1em)[#clean-name(r.term)],
          t3-num(r.coef),
          t3-num(r.median),
          [(#t3-num(r.lo), #t3-num(r.hi))],
          table.hline(stroke: if i == rs.len() - 1 { .5pt } else { 0pt }),
        ))
    })
    .flatten()
)

#figure(
  text(size: 8pt, table(
    columns: (1fr, 2fr, 1fr, 1fr, 1.2fr),
    align: (left, left, center, center, center),
    stroke: none,
    inset: 2pt,
    table.hline(),
    table.header([*Response*], [*Term*], [*Lasso coef.*], [*Boot. median*], [*95% CI*]),
    table.hline(),
    ..t3-rows,
  )),
  caption: [Top three terms per response from the lasso. CI is the 2.5th and 97.5th bootstrap percentile.],
) <tab:3>

= Discussion and Conclusion
// #req(
//   "~0.375 page",
//   "Interpretation of results in the context of the problem: analytic results are presented in Results, then possible relationships or causes are discussed here",
//   "Conclusion that answers the research question",
// )
In this analysis, sleep score was modeled as a function of sleep metrics, and these were then modeled as a function of external factors in order to understand how daily physiological factors influence sleep quality.
Sleep efficiency, sleep start, and hours spent below resting heart rate appear to be the most important factors for sleep quality.
By connecting these to non-sleep biometrics, I identified measures which could be causal tied to these sleep outcomes.
Suprisingly, activity seems to have a negative relationship with sleep quality with ... ... and ... correlating with calorie burn and ..., ..., and ,... correlating direclty with activity and heart rate, ...

== Limitations

I only have data on myself so the ...
This model assumes `overall sleep score` is a meaningful and accurate measure of sleep quality which reduces sleep down to a numerical score when people may have restful and rejuvinating sleep that scores poorly...
The fitted features could also be compared with those from other devices to help understand how their algorithms work...

#pagebreak()

#bibliography(title: "References", "refs.bib", style: "nature")


#set page(columns: 1)
= Supplemental Materials
// #show figure: it => align(left, [#it])
#set figure(numbering: n => "S" + str(n))
#counter(figure.where(kind: image)).update(0)

// #req("Optional: supporting figures/tables")

= Appendix

== Code
Code is available on my #link("https://github.com/canderson318/BIOS611_final", "Github").

// {
//     echo '```python'
//     find src -name '*.py' -not -path '*/__pycache__/*' | sort | while IFS= read -r f; do
//       printf '\n# ———— %s\n' "$f"
//       cat "$f"
//     done
//     echo '```'
//   } >> content/main.typ

#set text(.8em)

```python
