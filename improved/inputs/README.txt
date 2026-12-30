Inputs the code reads (one folder, given as the first argument of code/run_all.py). None is public. Column names are
ours; rename the columns of the real files to these, or change the names in code/build.py.

github_licences.csv        account_id, month (YYYY-MM), ghe_licenses, copilot_licenses. One row per account and month,
                           January 2021 to November 2025 (paper, section 3.1).
github_crm_2022_12.csv     account_id, next_review_month (YYYY-MM; blank when none). The first scheduled contract review
                           after the launch of GitHub Copilot, as recorded in December 2022 (sections 2.3, 3.1).
github_revelio_match.csv   account_id, rcid (blank when unmatched), match_method (algorithmic or agent), confidence
                           (high, medium, low, no_match; blank for algorithmic matches) (Appendix B.3, B.4).
revelio_company.csv        rcid, company_name, naics2, hq_region (Revelio region name), hq_country (Appendix B.7).
revelio_workforce_role_k150.csv
                           rcid, month (YYYY-MM), role_k150 (name of the 150-cluster role), count (headcount), inflow
                           (hires), outflow (separations); Revelio's adjusted series; rows may be absent for months with
                           no activity, which count as zero (sections 3.2, B.1, B.2).
role_k150_to_technical.csv role_k150, technical_role (one of the eight technical roles named in section 3.3, blank for
                           other roles). The paper does not print this list.
Optional:
public_sector_keywords.txt one keyword a line; organisation names that contain one are dropped as public sector
                           (Appendix B.7 note 15; the paper does not print its keywords).
manual_review_drops.csv    column rcid: firms removed on the authors' manual review (not printed).
