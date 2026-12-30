# Improvement of "AI-Assisted Programming and Labor Demand" (Raymond and Dillon)

arXiv 2611.31083, version 1 (title page dated 6 November 2026).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, that goes from the firm records the authors describe to Appendix Table A.9 (the quarterly reduced form, first stage and
Wald ratio for technical hires and separations), with tests on made-up files. It has never run on the authors' data, which are private. Everything
is in `improved/`. It holds none of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2611.31083. The authors published no code and no data for it. Section 2 of the report lists the places
  searched.
- **GitHub licence snapshots (monthly, 2021 to 2025) and the December 2022 record of each customer's next contract review**: private to GitHub
  (Microsoft); no public access route is stated.
- **Revelio Labs company and workforce files** (adjusted headcount, hires and separations by firm, month and 150-cluster role): licensed, for
  example through WRDS.
- **The match of GitHub accounts to Revelio firms, and the map from Revelio's 150 job clusters to the eight technical roles**: made by the
  authors, not published.

`improved/inputs/README.txt` lists the columns each file must have.

## Running

Python 3 with pandas and numpy. From `improved/`:

    python3 test/test_all.py               # makes the made-up files in fake/ (about 100 MB) and runs 28 tests
    python3 test/planted.py                # 17 planted errors, each must make a test fail
    python3 code/run_all.py fake/f1        # the chain on made-up files; on the real files, give their folder

The output on made-up files means nothing about real firms.
