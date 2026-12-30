# Improvement report: AI-assisted programming and labor demand

| | |
|---|---|
| Study | AI-Assisted Programming and Labor Demand |
| Authors | Lindsey Raymond and Eleanor Wiske Dillon, 2026 |
| Version used | arXiv 2611.31083, version 1 (title page dated 6 November 2026), https://arxiv.org/abs/2611.31083 |
| Census score before | 2 of 6: method described in detail; no code or data published |
| Census score after | 3 of 6: code written from the paper, from the firm records the authors describe to the main estimate, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 6.05 dollars at API list prices: 3.02 for the searches, the code and its checks and 3.03 for the second check and this repository |

## 1. Summary
The paper estimates that adopting GitHub Copilot lowers quarterly hiring of technical workers by 29 percent after one year (-0.340 log points, Appendix Table A.9, Panel A, quarter +4), among firms that adopted because a scheduled contract review came up. The authors published no code, and their data (GitHub's licence and contract records, Revelio Labs' hiring records) are private. This repository adds code, written from the paper, that goes from those records to the table, with tests on made-up files; it has never run on the authors' data, so no number of the paper is reproduced.

## 2. What the authors published
The paper only. On 29 December 2026 the arXiv page still showed version 1 with no code, data or ancillary files. The first author's site and the second author's research page link only to the paper. GitHub repository searches on the title and on its key words, and a DataCite search, found nothing. On 23 and 24 December the census project had also checked the MIT pages, the paper's source files on arXiv, Zenodo and Hugging Face (nothing), while OSF and Harvard Dataverse refused the search and openICPSR returned an error.

## 3. What was improved
`code/` holds the chain in Python. `build.py` follows the sample steps of Appendix Table A.3: accounts active in September 2022 with a first scheduled review after the January 2023 launch, the match to Revelio (algorithmic matches and agent matches of high or medium confidence), consolidation of several accounts of one firm, the two pre-launch match-quality filters, the exclusion of the public sector and the six headquarters regions. It then builds the balanced monthly panel of technical hires and separations (the sum over the roles mapped to the eight technical roles), the absorbing adoption indicator, calendar quarters and event time from the review quarter.

`bjs.py` is the imputation estimator of Borusyak, Jaravel and Spiess (2024): firm and quarter effects fitted on untreated firm-quarters only, the untreated outcome imputed for treated ones, and the unweighted mean of the gaps at each horizon. It gives the reduced form on log hires (quarters with positive hires), the first stage on adoption (the full panel), their ratio (equation 5), and the firm-block bootstrap with 1,000 draws that redoes both legs on the same draw.

`code/config.json` holds every open choice as a named switch; `out/choices.tsv` gives each with its place in the paper. `test/` holds the generator of made-up files, the tests and the planted errors.

## 4. How it was checked
All checks ran on made-up files that look like the records the paper describes: firms in many countries and regions, staggered reviews across 2023 with some in 2024 and 2025 and some blank, quarters with no hires, months with no Revelio rows, and non-technical roles with "Engineer" in their names. The generator writes truth files from its own variables, not from the code.
- T0: the estimator equals a least-squares fit with explicit firm and quarter dummies (gap below 1e-14).
- T1: the firms kept, and the count at each sample step, equal the generator's (531 firms from 900 made-up accounts).
- T2: technical hires, separations, adoption and event time in each of 9,558 firm-quarters equal the truth file.
- T3: on a low-noise made-up panel the Wald ratio at quarters +1 to +4 is within 0.05 of the effect planted by the generator (-0.20, a number of ours), and near zero for separations.
- T4: when the outcome is exactly a firm effect plus a quarter effect plus a constant times adoption, every bootstrap draw gives that constant (both legs on the same draw).
- T6: both legs, from the code's own matrices, equal a dummy-variable version written in the test, with zero-hire quarters and the last-treated cohort present.
- T7: the comparison cohort is exactly the firms whose review falls after December 2023, computed in the test from the review quarter (added at the second check).
- T8: in a copy of the made-up licence file, an account with licences in every month except September 2022 leaves the sample (added at the second check).
- T9: in copies of the made-up licence file, two accounts of one firm, each with licences at 60 percent of the firm's mean pre-launch headcount, drop the firm from the licence filter; at 45 percent each, the firm stays (added at the second check).
- T5, on printed numbers only: -0.073 / 0.215 rounds to -0.340, and exp(-0.340) - 1 is -29 percent.
Eleven errors were planted one at a time in a copy of the code, and each made at least one test fail: a firm-quarter misaligned by a month, non-technical "Engineer" roles counted as technical, the instrument dated a quarter late, levels of hires in place of logs, low-confidence matches kept, a wrong region filter, duplicate accounts not consolidated, quarterly hires from one month only, the first stage on the positive-hires sample, post-review quarters of the last-treated cohort kept as untreated, and the two bootstrap legs drawn apart. The second check planted six more (P12 to P17): the comparison cohort cut half a year late, the licence filter on the mean over the whole panel, the latest adoption month of duplicate accounts, the licence filter on software-engineer headcount, the active filter on any month of 2022, and the licences of only one of two accounts of a firm. Three of these (P12, P16, P17) passed the first 25 tests; T7, T8 and T9 were added, and all 17 planted errors now make a test fail. A run from a clean copy, with the made-up files made again, gave identical files. The first clean-copy run differed because the generator of made-up files drew roles in an order that changes between runs; it was fixed, and nothing in the code changed. A second check by a new agent (29 December 2026) wrote its own version of the panel and of both legs from the paper and the frozen note before reading this code; on the same made-up files it gave the same firm-quarter panel and the same estimates at quarters +1 to +4 (at +4: -0.112, 0.403, -0.277). Two clean copies under different hash seeds gave identical made-up files and outputs. No code changed at the second check, so no estimate moved.

## 5. What it does not do
It reproduces no number of the paper: it has never run on GitHub's or Revelio's records. It does not rebuild the matching of GitHub accounts to Revelio firms (name matching, the agent-assisted search and human review): it starts from the match table. The map from Revelio's 150 job clusters to the eight technical roles is not printed, so it is an input the user must supply. The keyword list and the manual review used to drop public-sector bodies are not printed either. The standard errors printed beside the two legs are bootstrap standard deviations, not the analytic clustered variance of Borusyak, Jaravel and Spiess, so they may differ slightly from the paper's. The monthly event studies, the role-by-seniority results and the robustness checks are not built.

## 6. Choices the paper does not state
- Which licence count the "licences purchased" filter uses: the count in September 2022, the sample's baseline month.
- How duplicate accounts of one firm are consolidated: licences summed, earliest review and earliest adoption.
- The quarterly adoption indicator: adopted by the last month of the quarter.
- The first stage runs on the full panel; the identical first-stage column in both panels of Table A.9 supports this.
- Event time in calendar quarters from the quarter of the review month.
- Reviews after December 2023 form the comparison group and enter only before their review.
- The six headquarters regions listed in the paper's note on the sample, which leave out Eastern Europe. The paper also says the sample covers the Americas and Europe and that the excluded firms are in Asia, Africa, the Middle East and Oceania; the excluded count fits either reading. The region list is a switch in `code/config.json`.
- Bootstrap seed 2678.
Every choice, with its place in the paper, is in `out/choices.tsv` and `code/config.json`.

## 7. How to get the data
GitHub's licence snapshots and its December 2022 record of review dates belong to GitHub (Microsoft); no public access route is stated. Revelio Labs' company and workforce files are licensed (for example through WRDS). The match table and the map of job clusters to technical roles were made by the authors and would have to come from them. Nothing was obtained, and the repository holds no data. `inputs/README.txt` lists the columns each file must have.

## 8. How to run it
Python 3.11 with numpy 1.26 and pandas 2.2. From the folder `improved/`: `python3 code/run_all.py <inputs folder>` writes `out/main.txt` (both panels of Table A.9). `python3 test/test_all.py` makes the made-up files (in `fake/`, about 100 MB, not kept in the repository) and runs the tests. `python3 test/planted.py` runs the planted errors. A run with 1,000 draws on 531 made-up firms takes a few seconds.

## 9. Files
`improved/`: `code/` (the chain and its switches), `test/` (generator of made-up files, tests, planted errors), `inputs/` (what each input holds, and where it would come from; no data), `out/` (output on made-up files, which means nothing about real firms; the checks; the planted errors; the choices), `log/frozen.txt` (the choices and tests, written before any code ran).
