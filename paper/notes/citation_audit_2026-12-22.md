# Citation audit, 2026-12-22

Scope: every entry in `paper/draft.md` § References (37 items), every in-text claim marked † or ‡, the Thoppe citation flagged in REVIEW.md, and the novelty sweep (REVIEW.md §6 item 1). No existing file was edited.

**How this was checked.**
- **Bibliography.** Metadata for the 33 arXiv entries came from the arXiv API (export.arxiv.org, one batch query, latest versions). Venues came from one Semantic Scholar batch query, checked against PMLR and the ACL Anthology where they differed. The four classical papers were checked through Crossref, with DOIs. Rajkumar & Agarwal was checked on its PMLR page, and Mitchell's note was opened as a PDF.
- **Claims.** These were checked against full texts: arXiv HTML, or PDFs read in full for Wills, Gopalan and Shi.
- **Sources that could not be opened.** The two 1963 Huber papers sit behind a bot wall on Project Euclid. For those I used the first-page text that Semantic Scholar returns and the reproduction in Hamilton et al. §2.4. DBLP also refused automated queries, so venues come from Semantic Scholar, PMLR and the ACL Anthology instead.

## 1. Summary tables

### 1a. References (37)

| # | Entry (as in draft) | Verdict | What to change |
|---|---|---|---|
| 1 | An, Nakshbandi, Du. Differential Voting. 2601.18824 | CORRECTED (minor) | full title |
| 2 | Azar et al. IPO. 2310.12036 | OK | venue: AISTATS 2024 |
| 3 | Bühlmann, Huber 1963, AMS 34:501–510 | OK | drop ‡; issue 2; DOI |
| 4 | Chidambaram et al. 2405.15065 / 2510.15716 | CORRECTED (minor) | full title; the two ids are the same paper |
| 5 | Chowdhury, Kini, Natarajan. Provably Robust DPO. 2403.00409 | CORRECTED (minor) | full title; ICML 2024 |
| 6 | Im, Li 2024. 2403.18742 | OK | ICML 2024 |
| 7 | Im, Li 2025. 2510.01458 | OK | TMLR 2026 |
| 8 | Dubois et al. Length-Controlled AlpacaEval. 2404.04475 | CORRECTED (minor) | full title; COLM 2024; drop ‡ |
| 9 | Duchi, Mackey, Jordan. 1204.1688 | CORRECTED (minor) | add year and journal (Ann. Statist. 2013) |
| 10 | Dumoulin et al. 2311.14115 | OK | TMLR 2024 |
| 11 | Ge et al. Axioms. 2405.14758 | OK | NeurIPS 2024 |
| 12 | Gölz, Haghtalab, Yang. 2505.23749 | CORRECTED (minor) | full title; NeurIPS 2025 |
| 13 | Gopalan, Ray Chowdhury, Banerjee. 2510.20413 | OK | ICLR 2026 |
| 14 | Hamilton, Tawn, Firth. 2312.13619 | OK | Statistical Science (DOI 10.1214/25-STS1007) |
| 15 | Huang et al. Post-hoc Reward Calibration. 2409.17407 | OK | drop ‡; ICLR 2025 |
| 16 | Huber 1963, AMS 34:511–520 | OK | drop ‡; issue 2; DOI |
| 17 | Jiang, Lim, Yao, Ye. 0811.1067 | CORRECTED (minor) | add Math. Program. 127(1):203–244, 2011; drop ‡ |
| 18 | Joe 1988, Ann. Statist. 16:915–925 | OK | issue 2; DOI |
| 19 | LD-DPO. 2409.06411 | **CORRECTED** | authors and title were missing |
| 20 | Liang et al. ROPO. 2404.04102 | CORRECTED (minor) | full title; ICML 2025 |
| 21 | Meng et al. SimPO. 2405.14734 | CORRECTED (minor) | full title; NeurIPS 2024 |
| 22 | Mitchell, cDPO note, 2023 | **CORRECTED** | title is "… & relationship to IPO"; technical note with URL |
| 23 | Park et al. R-DPO. 2403.19159 | **CORRECTED** | title is "… in Direct Preference Optimization"; venue Findings of ACL 2024 |
| 24 | Procaccia, Schiffer, Zhang. 2501.09254 | OK | ICML 2025 |
| 25 | Ren, Sutherland. 2407.10490 | OK | ICLR 2025 |
| 26 | Rafailov et al. DPO. 2305.18290 | CORRECTED (minor) | id is right, drop ‡; full title; NeurIPS 2023 |
| 27 | Rajkumar, Agarwal, ICML 2014 | OK | title exact; PMLR 32(1):118–126; drop ‡ |
| 28 | SamPO. 2406.10957 | **CORRECTED** | authors and title were missing |
| 29 | Shi et al. 2505.19770 | OK | published version is ICML 2026, PMLR 306 |
| 30 | Shirali et al. 2502.16320 | OK | EAAMO 2025 |
| 31 | Singhal et al. 2310.03716 | OK | drop ‡; COLM 2024 |
| 32 | Siththaranjan et al. 2312.08358 | CORRECTED (minor) | title has a subtitle; drop ‡ |
| 33 | Tang et al. GPO. 2402.05749 | CORRECTED (minor) | full title; ICML 2024 (the arXiv comment wrongly says 2023) |
| 34 | van Rooyen, Menon, Williamson. 1505.07634 | OK | NeurIPS 2015 |
| 35 | Wills, Li, Ying, Zhou. 2610.25856 | OK | exists, v1 of 2026-10-19 |
| 36 | Xiao et al. 2506.12350 | CORRECTED (minor) | full title |
| 37 | Zhao et al. SLiC-HF. 2305.10425 | CORRECTED (minor) | full title |

**Counts: 19 OK, 18 CORRECTED, 0 NOT FOUND.**
- 4 of the CORRECTED entries are substantive: LD-DPO, SamPO, Mitchell and Park.
- The other 14 only complete a truncated title or add a missing year or venue.
- Every arXiv identifier, author list and year in the draft is right where one is given. There are no wrong ids, including the 2026 ids 2601.18824 and 2610.25856.
- The list is out of alphabetical order: "Im, Li" sits between Chowdhury and Dubois, and Ren comes before Rafailov.

### 1b. In-text † / ‡ claims (36)

| # | Draft line | Claim | Verdict |
|---|---|---|---|
| C1 | L295 | Wills et al. Thm 9, 12: curl vanishes iff BT; lower bound on excess logistic risk | **PARTLY**: the "iff" is Thm 7; the lower bound is Thm 9 (and Thm 11) and needs boundedness; Thm 12 is an upper bound only |
| C2 | L26, Cor. 1 | Wills et al. bound excess risk below by a related curl; the curl is θ-independent | SUPPORTED |
| C3 | L299 | Gopalan Prop. 1, 3, 9: projection, reversal, AuxDPO recovers in-class optimum | SUPPORTED |
| C4 | L114 | expressivity/distortion split implicit in Gopalan Prop. 9 | SUPPORTED (as "implicit") |
| C5 | L179 | instance of Gopalan Prop. 3; AuxDPO returns θ = −0.5 | **PARTLY**: θ = −0.50 is in their App. B.4, Table 4, not in Prop. 3 |
| C6 | L114 | Shi et al. Prop. 3 | SUPPORTED |
| C7 | L299 | Shi et al. Prop. 3 compare RLHF and DPO in class | SUPPORTED |
| C8 | L299 | Park et al. §4.6 regress implicit reward on length | SUPPORTED |
| C9 | Table 1 | R-DPO is "logistic in h − α·len" | **PARTLY**: sign; Park Eq. 9 gives h + α·len (the verdict of the row is unaffected) |
| C10 | L88, L293 | An et al. Table 1 calls logistic, exponential and hinge "Borda-like", without a condition | SUPPORTED |
| C11 | L297 | Ren & Sutherland Prop. 1 is the one-step eNTK form for DPO | **PARTLY**: Prop. 1 is the generic softmax version; the DPO form is Eq. 7, §3.2 |
| C12 | L297 | Im & Li 2024 relate speed to distinguishability | SUPPORTED (Thm 4.1) |
| C13 | L297 | Im & Li 2025: finite-step, flips, linear models, (1−2ε)² | SUPPORTED (Thm 3.3); "linear" means a last-layer model on fixed features |
| C14 | L297 | van Rooyen et al.: symmetric noise scales the signal by 1−2η | SUPPORTED (Eq. 2, App. C) |
| C15 | Table 1 | cDPO row, g = −(1−2e)x (Chowdhury Eq. 11; Mitchell Eq. 4) | SUPPORTED |
| C16 | Table 1 | robust DPO row, g = −x/(1−2e) (Chowdhury Eq. 12) | SUPPORTED |
| C17 | L163 (§3.5) | 1−2η attenuation behind robust DPO's correction | SUPPORTED (as an interpretation of Eq. 12 and Lemma 3.1) |
| C18 | L291 | Hamilton et al. §2.4, §3: sufficiency, max-entropy | SUPPORTED (max-entropy is §3.1; MLE form §3.2) |
| C19 | L37, L90, L291 | Bühlmann & Huber 1963 ‡: win counts sufficient for BT | SUPPORTED (first page and Hamilton §2.4; full PDF not opened) |
| C20 | L90, L291 | Huber 1963 ‡: row sums not sufficient outside the BT form | SUPPORTED (first page; Huber's "form" is an exponential family, which is BT for win/loss) |
| C21 | L291 | Siththaranjan Thm 3.1: BTL orders by Borda count | SUPPORTED |
| C22 | L291 | Procaccia Thm 2.3, 4.2: weighted, cardinal versions | SUPPORTED |
| C23 | L291 | Shirali Prop. 4.2, §4.3 state it for DPO and IPO | **PARTLY**: IPO is in the remark after Prop. 4.2 (§4.2); §4.3 is about sampling dependence |
| C24 | L295 | Shirali §7.3 trains on synthetic annotator mixtures | SUPPORTED |
| C25 | L291 | Gölz §3.1 uses the Borda ordering | SUPPORTED |
| C26 | L293 | Azar Eq. 8: squared loss optimises total preferences | SUPPORTED (Eq. 8 is the objective; the loss is Eq. 17) |
| C27 | Table 1 | IPO row from Azar Eq. 17 | SUPPORTED |
| C28 | L295 | Dumoulin §5.2 trains on synthetic annotator mixtures | SUPPORTED |
| C29 | Table 1 | GPO Table 1 loss forms (logistic, hinge/SLiC, truncated quadratic, exponential, savage) | SUPPORTED |
| C30 | L293 | GPO posed without assuming BT | SUPPORTED |
| C31 | L37, L90, L293 | GPO's Taylor expansion implies second-order Borda-sufficiency (‡) | SUPPORTED as an inference (§4.1, App. B.2); Tang et al. never mention Borda |
| C32 | Table 1 | SLiC-HF hinge, δ, no reference | SUPPORTED (Zhao Eq. 4) |
| C33 | Table 1 | ROPO form, α = 14, filtering; 0.073 | SUPPORTED (Liang Eq. 11) |
| C34 | Table 1 | SimPO γ inside sigmoid, γ 0.5–1.5; 0.015 / 0.019 | SUPPORTED (Meng Eq. 6) |
| C35 | L67, L293 | Jiang et al. ‡: gradient/cyclic (Hodge) decomposition | SUPPORTED |
| C36 | L299 | Singhal, Dubois, Huang, SimPO, LD-DPO, SamPO ‡ study length bias | SUPPORTED (titles and abstracts) |

**Counts: 31 SUPPORTED, 5 PARTLY (C1, C5, C9, C11, C23), 0 NOT SUPPORTED, 0 COULD NOT ACCESS.** C19 and C20 rest on first-page text and a secondary source, not on the full 1963 PDFs.

---

## 2. Reference details

Fields below are the corrected ones. Sources are arXiv API records (latest version), Semantic Scholar and Crossref.

1. **An, Nakshbandi, Du.**
   - Full title: *Differential Voting: Loss Functions For Axiomatically Diverse Aggregation of Heterogeneous Preferences*.
   - arXiv:2601.18824 (v1, 2026-01-25). Authors Zhiyu An, Duaa Nakshbandi, Wan Du. No venue.
2. **Azar, Rowland, Piot, Guo, Calandriello, Valko, Munos.** *A General Theoretical Paradigm to Understand Learning from Human Preferences*. arXiv:2310.12036. AISTATS 2024, PMLR 238:4447–4455. The draft is OK.
3. **Bühlmann, H. and Huber, P. J.** *Pairwise Comparison and Ranking in Tournaments*. Ann. Math. Statist. 34(2):501–510, 1963. doi:10.1214/aoms/1177704161 (Crossref). Matches the draft, so drop ‡.
4. **Chidambaram, Seetharaman, Syrgkanis.**
   - Full title: *Direct Preference Optimization With Unobserved Preference Heterogeneity: The Necessity of Ternary Preferences*.
   - The ids: 2405.15065 v1 is from 2024-05; v2 (2025-10-17) was retitled. 2510.15716 (2025-10-17) is a duplicate submission with the same title, and Semantic Scholar merges the two.
   - Cite one id, preferably 2405.15065 with "2024 (v2 2025)".
   - The arXiv record for 2510.15716 misspells "Vinary". The correct spelling is "Karthik Vinay Seetharaman".
5. **Ray Chowdhury, S., Kini, A., Natarajan, N.**
   - Full title: *Provably Robust DPO: Aligning Language Models with Noisy Feedback*. arXiv:2403.00409, ICML 2024 (PMLR 235).
   - The first author's surname is "Ray Chowdhury", as the draft already writes it for the Gopalan entry.
6. **Im, S., Li, Y.** *Understanding the Learning Dynamics of Alignment with Human Feedback*. arXiv:2403.18742. ICML 2024, PMLR 235:20983–21006. OK.
7. **Im, S., Li, Y.** *How Well Can Preference Optimization Generalize Under Noisy Feedback?* arXiv:2510.01458 (v3). TMLR 2026. arXiv lists the second author as "Sharon Li", the same person as Yixuan Li. OK.
8. **Dubois, Galambosi, Liang, Hashimoto.** *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators*. arXiv:2404.04475. COLM 2024. Authors and id are right; drop ‡.
9. **Duchi, Mackey, Jordan.** *The asymptotics of ranking algorithms*. Ann. Statist. 41(5):2292–2323, 2013. doi:10.1214/13-AOS1142. arXiv:1204.1688. The draft gives no year.
10. **Dumoulin, Johnson, Castro, Larochelle, Dauphin.** arXiv:2311.14115. TMLR 2024. OK.
11. **Ge, Halpern, Micha, Procaccia, Shapira, Vorobeychik, Wu.** *Axioms for AI Alignment from Human Feedback*. arXiv:2405.14758. NeurIPS 2024. OK.
12. **Gölz, Haghtalab, Yang.** *Distortion of AI Alignment: Does Preference Optimization Optimize for Preferences?* arXiv:2505.23749. NeurIPS 2025.
13. **Gopalan, Ray Chowdhury, Banerjee.** *Why DPO is a Misspecified Estimator and How to Fix It*. arXiv:2510.20413. ICLR 2026 (oral, per REVIEW.md). OK.
14. **Hamilton, Tawn, Firth.** *The many routes to the ubiquitous Bradley–Terry model*. arXiv:2312.13619 (v2). Statistical Science, doi:10.1214/25-STS1007 (from Semantic Scholar; volume and pages not checked). OK.
15. **Huang, Z., Qiu, Wang, Ponti, Titov.** *Post-hoc Reward Calibration: A Case Study on Length Bias*. arXiv:2409.17407. ICLR 2025. OK; drop ‡.
16. **Huber, P. J.** *Pairwise Comparison and Ranking: Optimum Properties of the Row Sum Procedure*. Ann. Math. Statist. 34(2):511–520, 1963. doi:10.1214/aoms/1177704162. The title in the draft is exactly right; drop ‡.
17. **Jiang, Lim, Yao, Ye.** *Statistical ranking and combinatorial Hodge theory*. Math. Program. 127(1):203–244, 2011. doi:10.1007/s10107-010-0419-x. arXiv:0811.1067. The in-text year (2011) is right; add it to the list entry.
18. **Joe, H.** *Majorization, Entropy and Paired Comparisons*. Ann. Statist. 16(2):915–925, 1988. doi:10.1214/aos/1176350843. OK.
19. **LD-DPO.**
   - Authors: Wei Liu, Yang Bai, Chengcheng Han, Rongxiang Weng, Jun Xu, Xuezhi Cao, Jingang Wang, Xunliang Cai.
   - Title: *Length Desensitization in Direct Preference Optimization*. arXiv:2409.06411 (v2, 2024-11-28). No venue found.
   - Short form: Liu et al., 2024.
20. **Liang, Chen, Qiu, Wang, Wu, Fu, Shi, Wu, Ye.** *ROPO: Robust Preference Optimization for Large Language Models*. arXiv:2404.04102. ICML 2025 (DBLP key conf/icml/…25, via Semantic Scholar).
21. **Meng, Xia, Chen.** *SimPO: Simple Preference Optimization with a Reference-Free Reward*. arXiv:2405.14734. NeurIPS 2024.
22. **Mitchell, E.** *A note on DPO with noisy preferences & relationship to IPO*. Technical note, v1.1, 25 November 2023. https://ericmitchell.ai/cdpo.pdf.
   - The PDF was opened; the URL is live.
   - Eq. 4 is L^ε_DPO = (1−ε)L_DPO(θ,y_w,y_l) + εL_DPO(θ,y_l,y_w), which matches the cDPO row of Table 1.
   - Chowdhury et al. cite it as: "Mitchell, E. A note on dpo with noisy preferences and relationship to ipo, 2023. URL https://ericmitchell.ai/cdpo.pdf."
   - The draft's title drops "& relationship to IPO".
23. **Park, Rafailov, Ermon, Finn.**
   - Title: *Disentangling Length from Quality in Direct Preference Optimization*. The draft has "in DPO".
   - Findings of ACL 2024, pp. 4998–5017. doi:10.18653/v1/2024.findings-acl.297. arXiv:2403.19159.
   - The paper itself writes the loss as L_R-DPO, so "R-DPO" is their name.
24. **Procaccia, Schiffer, Zhang.** *Clone-Robust AI Alignment*. arXiv:2501.09254. ICML 2025. OK.
25. **Ren, Y., Sutherland, D. J.** *Learning Dynamics of LLM Finetuning*. arXiv:2407.10490 (v4). ICLR 2025. OK.
26. **Rafailov, Sharma, Mitchell, Ermon, Manning, Finn.** *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. arXiv:2305.18290. NeurIPS 2023. The id from memory is correct.
27. **Rajkumar, A., Agarwal, S.** *A Statistical Convergence Perspective of Algorithms for Rank Aggregation from Pairwise Data*. ICML 2014, PMLR 32(1):118–126.
   - The title from memory is exact, and Siththaranjan et al. cite it the same way.
   - Abstract: matrix Borda count and BTL MLE converge to an optimal ranking under a "low-noise" condition. It is a consistency result, not a sufficiency or characterisation result.
28. **SamPO.**
   - Authors: Junru Lu, Jiazheng Li, Siyu An, Meng Zhao, Yulan He, Di Yin, Xing Sun.
   - Title: *Eliminating Biased Length Reliance of Direct Preference Optimization via Down-Sampled KL Divergence*. arXiv:2406.10957. EMNLP 2024 (main).
   - Short form: Lu et al., 2024.
29. **Shi, Song, Zhou, Zhang, Fazel, Du.** *Understanding the Performance Gap in Preference Learning: A Dichotomy of RLHF and DPO*. arXiv:2505.19770 (v6, 2026-10-31). ICML 2026, PMLR 306:112109–112149. The draft's 2025 is the arXiv year; consider citing the ICML version.
30. **Shirali, Nasr-Esfahany, Alomar, Mirtaheri, Abebe, Procaccia.** arXiv:2502.16320. Also in EAAMO 2025 (ACM, doi:10.1145/3757887.3767678). OK.
31. **Singhal, Goyal, Xu, Durrett.** arXiv:2310.03716. COLM 2024. OK; drop ‡.
32. **Siththaranjan, Laidlaw, Hadfield-Menell.** *Distributional Preference Learning: Understanding and Accounting for Hidden Context in RLHF*. arXiv:2312.08358. ICLR 2024. Add the subtitle and drop ‡.
33. **Tang, Guo, Zheng, Calandriello, Munos, Rowland, Richemond, Valko, Ávila Pires, Piot.** *Generalized Preference Optimization: A Unified Approach to Offline Alignment*. arXiv:2402.05749. ICML 2024. The arXiv comment says "ICML 2023", which is a typo in their record.
34. **van Rooyen, Menon, Williamson.** arXiv:1505.07634. NeurIPS 2015. OK.
35. **Wills, Li, Ying, Zhou.** *Statistical Learning Theory for Direct Preference Optimization*. arXiv:2610.25856 (v1, 2026-10-19, only version). OK.
36. **Xiao, Shi, Liu, Long, Su.** *Theoretical Tensions in RLHF: Reconciling Empirical Success with Inconsistencies in Social Choice Theory*. arXiv:2506.12350.
37. **Zhao, Joshi, Liu, Khalman, Saleh, Liu.** *SLiC-HF: Sequence Likelihood Calibration with Human Feedback*. arXiv:2305.10425.

---

## 3. Claim details

### Wills et al., arXiv 2610.25856 (PDF read in full)

**Where things are.**
- **The curl.** Defined in §4 (paragraph "Triangle-Curl", not a numbered Definition): (curl f)(x;y1,y2,y3) = f(x,y1,y2)+f(x,y2,y3)+f(x,y3,y1), and I(f) = E[(curl f)²].
- **Thm 7 (the "iff").** "under Assumption 8, I(f\*) = 0 if and only if preferences almost surely follow the Bradley–Terry model". This is the iff statement.
- **Thm 9 (both bounds).**
  - Upper bound: inf_s (L(Δs)−L\*) ≤ (1/8) inf E[(Δs−Δs\*)²] + (1/24) I(f\*).
  - Lower bound, only "if for every s∈S, δ < σ(Δs) < 1−δ and δ < σ(f\*) < 1−δ": (δ²/6) I(f\*) ≤ inf_s (L(Δs)−L\*).
- **Thm 11.** The ReLU / DPO-policy version, including a lower bound. Quote: "nonzero triangle-curl creates an irreducible excess-risk floor, regardless of network capacity".
- **Thm 12.** Finite-sample, upper bound only: "Theorem 12 separates the capacity-dependent approximation term, the structural triangle-curl term, and finite-sample estimation error".

**Verdicts.**
- **C1: PARTLY.** The numbers should be Thm 7, 9 and 11. The lower bound needs boundedness.
- **C2: SUPPORTED.**
  - Wills: "the triangle-curl depends only on the underlying preference distribution". So the curl is θ-independent.
  - Their pairs are drawn i.i.d. as (Y, Y′) ~ p(·|X)², which gives symmetric, label-independent weights. Corollary 1's hypotheses therefore hold in their setting.
  - Their curl lives on log-odds: I/3 is the squared residual of an L2 projection. "Related" is therefore the right word; it is not ε.
- **Sharper statement (optional, not in Wills).** The claim-checking fork derived it and I have not re-derived it. With logistic loss and the same weights, excess_P(θ) = excess_Q(θ) + ε_w (via Appendix A Remark 2). So the irreducible floor is exactly ε, and Wills's (δ²/6)·I is a lower bound on it. This would give Corollary 1 a one-line link to Wills.

### Gopalan et al., arXiv 2510.20413 (PDF read in full)

- **Prop. 1.** The DPO implicit reward is "arg min_{r∈R^β} Σ n_{s,a,a′} d_KL(p^BTL(r\*) || p^BTL(r))".
- **Prop. 3 ("Example of DPO with preference reversal and reward decrease").** "There exists a promptless policy optimization problem with three responses and linear softmax policy class parameterized with a 1-dimensional parameter θ … such that DPO … yields a policy π_θ such that (i) π_θ favors the response with second highest reward … (iii) π_θ⊤r\* < π_θ0⊤r\*."
  - The construction in the proof: r\* = [1,2,0] (or [2,3,1]), π_θ ∝ [e^θ, e^−θ, 1], n31 ≫ max{n12, n23}.
- **Prop. 9 ("Auxiliary variables bypass misspecification").** "for sufficiently large β > 0, the optimization (7) is minimized at θ = θ\* up to error O(ε)". Here θ\* is the in-class KL-regularised optimum (their Eq. 1).

**Verdicts.**
- **C3 and C4: SUPPORTED.** Prop. 9 holds for large β, BT labels, and up to O(ε).
- **C5: PARTLY.** Prop. 3 has neither AuxDPO nor a θ value. The values are in App. B.4, Table 4 (n12 = n23 = 5, n31 = 50): "DPO 0.40 … AuxDPO −0.50". Table 5 (balanced counts) also gives AuxDPO −0.50 and DPO −0.43.

### Shi et al., arXiv 2505.19770 (v1 and v6 read)

**C6, C7: SUPPORTED.** "Proposition 3. Under Condition 2, V^Π_{r\*} = V^{π_RLHF}_{r\*} ≥ V^{π_DPO}_{r\*}, and there exists an environment s.t. V^{π_RLHF}_{r\*} > V^{π_DPO}_{r\*}." Condition 2 is r\* ∈ F, π\* ∉ Π. The numbering is the same in v1 and v6.

### Park et al., arXiv 2403.19159

- **C8: SUPPORTED.** §4.6 "What Drives Length Exploitation?": "length explaining 30-46% of the reward variance (as measured by the R² of a linear regression of the implicit DPO reward on answer length)". In distribution: "weak to no length correlation".
- **C9: PARTLY (sign).**
  - Eq. 9 is −log σ(β·logratio(y_w) − β·logratio(y_l) + (α|y_w| − α|y_l|)): "an additional regularization term (α|y_w|−α|y_l|) in the logit".
  - So, with the draft's h, R-DPO is logistic in **h + α·len**. The shift is still antisymmetric, so the row's verdict ("exactly") stands.

### An et al., arXiv 2601.18824

**C10: SUPPORTED.**
- Table 1, "Existing aggregation objectives in (linear) RLHF-style social choice and their axiomatic properties", has three rows: BTL Σ log(1+exp(r(b)−r(a))), Exponential Σ exp(r(b)−r(a)) and Hinge Σ max(0, 1+r(b)−r(a)). All three are marked "Borda-like scoring".
- The caption says the checkmarks "follow the setting and claims discussed in Siththaranjan et al. (2024); Ge et al. (2024)". No condition on the loss is given.

### Ren & Sutherland, arXiv 2407.10490 (v4)

**C11: PARTLY.**
- Prop. 1 (Eq. 3) is the generic softmax one-step decomposition: "Δlog π^t(y|x_o) = −η A^t(x_o) K^t(x_o,x_u) G^t(x_u,y_u) + O(η²)", with K the empirical NTK.
- The DPO version is **Eq. 7 in §3.2, "Per-step Decomposition of the DPO Loss"**.

### Im & Li 2024, arXiv 2403.18742

**C12: SUPPORTED, Thm 4.1.** "behaviors with more distinguishability allow for a faster rate of change of weight parameters". The model is the unembedding layer trained on fixed embeddings.

### Im & Li 2025, arXiv 2510.01458 (v3)

**C13: SUPPORTED, Thm 3.3 (formal version: Thm B.4).**
- The setting is GPO-family losses under ε-mislabelling, with only the unembedding matrix trained on vMF-distributed features.
- "the sample complexity for maintaining robustness up to noise rate ε significantly increases with N growing at least as Õ(1/γ²(1−2ε)²)".
- "Linear models" is acceptable shorthand; "last-layer model on fixed features" is more precise.

### van Rooyen et al., arXiv 1505.07634

**C14: SUPPORTED.**
- Eq. 2: η̄(x) = (1−2ρ)η(x) + ρ, citing Natarajan et al. 2013.
- App. C: 2η̄−1 = (1−2ρ)(2η−1), and "the optimal scorers on the clean and corrupted distributions only differ by a scaling".

### Chowdhury et al., arXiv 2403.00409

- **C15: SUPPORTED.** Eq. 11: "Mitchell (2023) called this method conservative DPO (cDPO)".
- **C16: SUPPORTED.**
  - Eq. 12: [(1−ε)L(w,l) − εL(l,w)]/(1−2ε). Lemma 3.1 shows it is unbiased.
  - The effective label is (P−e)/(1−2e), so g = −x/(1−2e) as in the draft.
- **C17: SUPPORTED as interpretation.** The paper never says "attenuation". Its 1/(1−2ε) normalisation is the inverse of that attenuation, and its bounds carry "a multiplicative factor of the order 1/(1−2ε)".

### Hamilton et al., arXiv 2312.13619

**C18: SUPPORTED.**
- §2.4 "Wins as a sufficient statistic (Bühlmann and Huber, 1963)": "the wins vector w … is a sufficient statistic for the strength vector π".
- §3.1 "Maximum entropy with retrodictive criterion (Henery, 1986; Joe, 1988)". §3.2 gives the MLE form.

**Worth crediting.** Hamilton's §2.4 proof of the converse is the triangle-flow construction of Appendix A(iii). They move one count round k→l→m→k, which leaves the wins equal, and equal likelihoods force the log-odds round the triangle to sum to 0. The Proof idea (L67) should credit it alongside Jiang et al.

### Bühlmann & Huber 1963; Huber 1963

The PDFs were not opened (bot wall).
- **C19: SUPPORTED.**
  - B–H's first page: they "exhibit a class of such structures for which the usual ranking procedure by scores s_i is optimal".
  - Hamilton §2.4 reproduces the sufficiency argument and its converse.
- **C20: SUPPORTED.**
  - Huber's first page: "s = (s1, …, sn) is a sufficient statistic … Under suitable regularity conditions, the converse also holds: if the distributions of the xij are not of this form, then s is not sufficient, and the row sum procedure is not optimal".
  - He adds that tournaments without draws "ha[ve] been treated in the joint paper [1]".
  - Huber's "form" is a general exponential-family form; for win/loss outcomes it reduces to BT. The draft's wording is fair.

### Siththaranjan, Procaccia, Shirali, Gölz

- **C21 (Siththaranjan Thm 3.1): SUPPORTED.** "BTL preference learning implicitly aggregates hidden context according to Borda count … û(a) > û(b) ⇔ BC(a) > BC(b)". They add: "Similar results … were previously explored by Rajkumar & Agarwal (2014)".
- **C22 (Procaccia Thm 2.3, 4.2): SUPPORTED.**
  - Thm 2.3: the regularised MLE "is the solution to the system of equations AWR_D(x) = λ r̂(x) + ÂWR(x)". Thm 4.2 is the weighted version.
  - The weights are per alternative, not general pair weights.
- **C23 (Shirali Prop. 4.2, §4.3): PARTLY.**
  - Prop. 4.2 covers DPO only: "DPO's induced reward … has the same ordering over responses as NBC(·|x)".
  - IPO is in the following remark (§4.2): "IPO uses NBC as its objective".
  - §4.3 is about sampling dependence: "although data collection is irrelevant in defining the optimal policy, it does affect π_DPO".
- **C24 (Shirali §7.3): SUPPORTED.** "LoRA … Llama-3-8B … three user types with distinct length-based rewards". §7.2 also uses a three-type mixture, in a tabular environment.
- **C25 (Gölz §3.1): SUPPORTED.** "the Bradley-Terry MLE rewards are ordered by their alternatives' Borda score". The DPO equivalence is in their App. E.3.

### Azar et al.; Dumoulin et al.

- **C26: SUPPORTED.** Eq. 8 is "direct regularized optimisation of *total preferences*": max_π p\*(π≻μ) − τ KL. The squared loss that optimises it is Eq. 17.
- **C27: SUPPORTED.** Eq. 17 is E[(h_π − τ⁻¹/2)²], so κ = τ⁻¹/2.
- **C28: SUPPORTED.** Dumoulin §5.2: the "'annotator mixture' dataset contains a mixture of preferences from a synthetic annotator who likes short sequences and a synthetic annotator who likes long sequences". These are small Transformers on LM1B, not LLM alignment.

### Tang et al. (GPO), arXiv 2402.05749

- **C29: SUPPORTED.** Their Table 1 lists:
  - logistic (DPO), hinge max(0, 1−βρ) (SLiC), squared (IPO);
  - exponential, truncated quadratic and Savage as "N/A" (no existing method).
  - On SLiC: "The original SliC algorithm … also includes a supervised learning component, which we do not discuss here".
- **C30: SUPPORTED.** "we do not make any assumption on the preference structure p(y≻y′), e.g., it may not come from a Bradley-Terry (BT) model".
- **C31: SUPPORTED as an inference; the ‡ can go.**
  - §4.1: "Taylor expansion around ρ_θ = 0 … f(0) + f′(0)β·E[ρ_θ] (preference optimization) + f″(0)β²/2·E[ρ_θ²] (offline regularization)".
  - App. B.2: the second-order expansion recovers the IPO loss.
  - Tang et al. do not mention Borda.

### Loss forms: SLiC-HF, ROPO, SimPO

- **C32 (SLiC-HF): SUPPORTED.** Zhao Eq. 4: max(0, δ − log P_θ(y⁺|x) + log P_θ(y⁻|x)) − λ log P_θ(y_ref|x). There is no reference policy, and δ = 1 in their experiments.
- **C33 (ROPO): SUPPORTED.**
  - Liang Eq. 11: ℓ = 4α/(1+α)²·ℓ_dpo + 4α²/(1+α)²·σ(−m).
  - "use α=14 in our main experiments"; "we filter out the N−N_ρ samples with the largest losses".
  - Re-derived: α/(24+12α) = 0.0729.
- **C34 (SimPO): SUPPORTED.**
  - Meng Eq. 6 has γ inside the sigmoid.
  - "setting β between 2.0 and 2.5 and γ between 0.5 and 1.5 leads to good performance".
  - Re-derived: 0.0154 at γ = 0.5 and 0.0193 at γ = 1.5.

### Jiang et al., arXiv 0811.1067

**C35: SUPPORTED.** "an orthogonal decomposition of the edge flow into three components: a gradient flow that is globally acyclic, a harmonic flow … and a curl flow that is locally cyclic". The paper also says it "generalizes the classical Borda Count method".

### Length-bias papers (C36)

**SUPPORTED** from titles and abstracts (Section 2 above):
- Singhal: length correlations in RLHF.
- Dubois: length-debiased AlpacaEval.
- Huang: post-hoc length-bias calibration.
- LD-DPO: length desensitisation.
- SamPO: "biased length reliance" of DPO.
- SimPO: a length-normalised, reference-free reward.

---

## 4. Thoppe citation

**Where it appears.** `grep -rni thoppe` shows that **Thoppe is not cited in `paper/draft.md` or `paper/latex/`**. He appears only in:
- REVIEW.md lines 13–14, 45 and 53;
- README.md lines 27, 175 and 225;
- HANDOFF.md line 151;
- READING.md line 30.

The "AAAI 2025" claim is only in REVIEW.md line 14, and REVIEW.md had already flagged it as unverified. README.md line 27 cites arXiv 2510.07436 correctly, with no venue.

**What I could check.**
- **No AAAI paper found.** Web searches for "Gugan Thoppe AAAI 2025" and for Naskar–Thoppe at AAAI found no AAAI paper.
- **arXiv records.** The arXiv author query au:Thoppe lists 18 papers from 2023 to 2026. None has an AAAI journal-ref or comment; the only venue noted is NeurIPS 2025 (2507.05077, histopathology).
- **Research page.** Thoppe's research page links only to Google Scholar, which I did not open.
- **The two "parameter-free" papers are arXiv-only:**
  - arXiv:2508.05984, *Parameter-free Optimal Rates for Nonlinear Semi-Norm Contractions with Applications to Q-Learning* (Naskar, Thoppe, Gupta; v2 2026-03-21).
  - arXiv:2510.07436, *Parameter-Free Federated TD Learning with Markov Noise in Heterogeneous Environments* (Naskar, Thoppe, Negi, Gupta; 2025-10-08).
- **Not checked:** "Gopalan and Thoppe, Does DQN Learn?" is arXiv:2205.13617 (2022). The arXiv record has no journal-ref, and the IEEE TAC 2025 venue remains unverified.

**Verdict: NOT FOUND as AAAI 2025.** Wherever it is mentioned, cite the two arXiv versions above. The paper itself needs no change.

---

## 5. Novelty sweep

**What was claimed.**
- **Theorem A:** a margin loss is Borda-sufficient for every class iff its odd part g is linear. It comes with a cycle condition on a given class, a cubic-order coefficient g‴(0)/6g′(0), and the hinge exception.
- **Corollary 1:** labels and their weight-matched BT projection give the same population loss, up to a θ-constant, at every θ for every class.
- **The twin:** a Borda-matched BT twin used as an experimental control.

**Coverage.**
- 20 arXiv API queries, 16 web searches, and targeted lookups. The query list is at the end of this section.
- Semantic Scholar's search API returned HTTP 429 on all 8 queries, so it is not covered. Google Scholar was not used.
- Forward citations of Wills et al. and Pukdee et al. were not traced.
- Full text was read for Pukdee et al. (§7.5, App. D.4; I re-checked App. D.4 myself), SHPO, Holliday et al. and Rajkumar & Agarwal 2014. The rest were checked from abstracts.
- All four new arXiv ids below were confirmed through the arXiv API.

### Closest papers

| Paper | Overlap |
|---|---|
| **Pukdee, Balcan, Ravikumar. *What Does Preference Learning Recover from Pairwise Comparison Data?* arXiv:2602.10286 (v3), ICML 2026.** Not cited in the draft. | **Closest to the twin design.** See the details below. |
| **Liu, Ma, Xing, Yu. *Sparse Hodge Preference Optimization: Fine-Tuning Language Models toward Alignment beyond Transitive Preferences* (SHPO). arXiv:2611.30135 (v2, Nov 2026).** Not cited. | Hodge decomposition applied to DPO. See the details below. |
| **Holliday, Lesnikowski, Maura-Rivero. *An Axiomatic Analysis of DPO and NLHF as Reference-Dependent Probabilistic Voting Rules*. arXiv:2611.39371, NeurIPS 2026.** Not cited. | Prop. 2.4 (attributed to Ford): the DPO optimum is fixed implicitly by Borda scores. Prop. 2.8 (Anderson et al. 2009): it gives the Borda ranking for linear orders. These are optimum-only statements about voting rules, with no gradients and no loss characterisation. |
| **Rajkumar & Agarwal, ICML 2014** (cited, now read) | Thm 16: BTL maximum likelihood recovers the optimal (Borda) ranking under a "low-noise" condition that is more general than BTL. It is ordinal, for unrestricted scores, has no characterisation across losses and no cycle-flow argument. It is the ordinal, unrestricted ancestor of Siththaranjan's Thm 3.1. |
| Rajkumar, Ghoshal, Lim, Agarwal, ICML 2015, PMLR 37:665–673 (abstract) | Condorcet winners under cyclic preferences. No overlap. |
| Xu, Seyfioglu, Bouyarmane. *Margin Dynamics for Large Language Model Alignment*. arXiv:2611.21766 (abstract) | "label noise induces a qualitative phase transition in DPO (unbounded → bounded)". Related to §3.5's fixed-budget law, but it is not a label-only Borda-target prediction. |
| Background, abstracts only, no overlap with Theorem A | Sun et al. 2411.04991; Zhang et al. GPM 2410.02197; NLHF 2312.00886; SPO 2401.04056; MaxMin-RLHF 2402.08925; Huang et al. "Transitivity Meets Cyclicity" (ICML 2026); Zhang & Ranganath 2502.10505; Kallus 2512.21917 |

**Pukdee et al., in detail.**
- **Theorem 5.2** shows that the BT objective is a KL projection of the comparison distribution onto the BT family.
- **§7.5 and App. D.4** build "a synthetic non-BT CPRD by perturbing a ground-truth BT CPRD in a way that breaks BT representability while preserving the same BT projection target".
  - The perturbation is "a sum of signed circulations on directed 3-cycles".
  - It obeys the "zero-flow condition" Σ_{j≠i} g_x(i,j) = 0 (Eq. 194). That is the divergence-free cycle-flow argument of Theorem A(iii).
  - Result: "the learned reward converges to the same BT target" in both settings, while the probability MAE stays higher in the non-BT setting.
- **Where it is narrower than the draft:**
  - It is synthetic reward-model training with the BT objective, not DPO and not an LLM.
  - It argues stationarity at the target, not equal gradients at every θ.
  - It covers the logistic loss only, and Borda is never mentioned.
  - It goes from BT to non-BT; the draft's twin goes from non-BT to BT.

**SHPO, in detail.**
- It says "the DPO pairwise score is a gradient flow and its circulation vanishes on every closed loop" and "The DPO score cannot capture the curl component".
- It describes DPO as recovering "only the transitive BT projection of cyclic preference data".
- This is a statement about what DPO's scores can represent (Thm IV.3). It is not a statement that the loss or gradient is blind to the curl, and it has no Borda, no loss characterisation and no matched control.

### Conclusion

**Theorem A, Corollary 1 and the label-only predictions.**
- No paper found contains Theorem A: the iff over margin losses, the cycle condition, the cubic-order coefficient or the hinge exception.
- No paper found contains Corollary 1 as stated: equal population DPO loss up to a constant, hence equal gradients, at every θ and for every class.
- No paper found makes label-only predictions of a Borda target's tilt, or of KL and step-size effects across kinds of misspecification.

**The matched-twin control is partly anticipated.** Pukdee et al. (ICML 2026) already construct a non-BT distribution with the same BT projection by adding zero-row-sum 3-cycle circulations, and show that BT learning recovers the same target. The draft must cite it and narrow the novelty claim for the twin. What remains new:
- the DPO/LLM version;
- the statement at every θ and for any policy class;
- the twin built from a given non-BT mixture, rather than by perturbing a BT distribution;
- the contrast across loss families (the exponential loss sees the difference).

**Synthetic annotator mixtures with a known reward.** Nothing beyond what the draft already cites (Dumoulin §5.2, Shirali §7.2–7.3, Chidambaram).

### Should cite but doesn't

1. **Pukdee et al. 2026 (required).** Cite it in §2 ("Distance from BT and the twin"), in contribution 1, and under "DPO under non-BT labels".
2. **SHPO (Liu et al. 2026).** Cite it next to Wills et al. It states informally that DPO cannot represent the curl component.
3. **Holliday et al. 2026.** Cite it under "Borda and BT", for the exact DPO–Borda relation at the optimum.
4. **Optional:**
   - Margin Dynamics (Xu et al. 2026), beside §3.5.
   - MaxMin-RLHF (Chakraborty et al., arXiv:2402.08925) and GPM (Zhang et al., arXiv:2410.02197), as background on heterogeneous and intransitive preferences.
   - Natarajan et al. 2013, the original source of van Rooyen's Eq. 2 (not verified here).

### Queries run

**arXiv API (20):**
- all:"Bradley-Terry" AND DPO AND Borda
- intransitive AND "direct preference optimization"
- cyclic AND preferences AND DPO
- HodgeRank AND preference
- abs:"non-Bradley-Terry"
- Borda AND "preference optimization"
- "synthetic annotators" AND DPO
- "label noise" AND DPO AND dynamics
- Bradley-Terry AND misspecification AND preference
- abs:Borda AND abs:DPO
- abs:Borda AND abs:"Bradley-Terry"
- intransitive AND preference AND alignment
- "preference heterogeneity" AND DPO
- annotator AND mixture AND DPO
- "win counts" AND sufficient
- "noisy preferences" AND DPO AND KL
- Hodge AND alignment
- "general preference" AND "Bradley-Terry" AND DPO
- "pairwise surrogate" AND Borda
- ti:"Ranking from Stochastic Pairwise Preferences"

**Web search (16).** The searches below targeted:
- DPO's invariance to the non-BT component and Borda-score sufficiency;
- which pairwise surrogates depend only on Borda scores;
- synthetic annotator mixtures with a known reward;
- DPO under label-flip noise, with dynamics and a KL scaling of 1−2η;
- Rajkumar & Agarwal 2014 and Rajkumar et al. 2015;
- Hodge decomposition, the curl component and DPO;
- predicting the Borda target before training;
- the "Bradley-Terry projection" and a matched control;
- the cyclic part not affecting the logistic minimiser;
- a gold-reward testbed with annotator heterogeneity;
- Borda in a restricted class with gradient dependence on win rates;
- Pukdee et al.;
- noisy labels and KL or margin dynamics;
- "row sums … odd part linear … Cauchy equation".

**Semantic Scholar (8, all HTTP 429):** the same phrasings as the task brief.

---

## 6. Recommended edits to draft.md (old → new)

Each line number refers to the draft as of commit 2c5a218.

**E1 (L295, Wills numbering).**
- Old: `Wills et al. (2026, Thm 9, 12 †) define a triangle-curl that vanishes iff preferences are BT and bound the excess logistic risk below by it; Corollary 1 adds that this floor is constant in θ.`
- New: `Wills et al. (2026) define a triangle-curl of the preference log-odds that vanishes iff preferences are BT (Thm 7) and, when scores and preferences are bounded away from 0 and 1, bound the excess logistic risk below by it, for any score class (Thm 9) and for ReLU DPO policies (Thm 11); Thm 12 adds finite-sample upper bounds. Corollary 1 adds that this floor is constant in θ.`

**E2 (L179, Gopalan pointer).**
- Old: `In the instance of Gopalan et al.'s Proposition 3 (†) DPO reverses the preference and AuxDPO returns the predicted θ = −0.5.`
- New: `In the instance of Gopalan et al.'s Proposition 3 (r* = [1,2,0], π_θ ∝ [e^θ, e^{−θ}, 1]) DPO reverses the preference and AuxDPO returns the predicted θ = −0.5, as in their App. B.4, Table 4.`
- Before applying this, check that the testbed uses their counts (n12 = n23 = 5, n31 = 50) before claiming a match.

**E3 (Table 1, R-DPO sign).**
- Old: `R-DPO and AuxDPO (logistic in $h-\alpha\cdot\mathrm{len}$ and $h+\delta$ respectively)`
- New: `R-DPO and AuxDPO (logistic in $h+\alpha\cdot\mathrm{len}$, Park et al. Eq. 9, and $h+\delta$ respectively)`

**E4 (L297, noisy-label dynamics paragraph).**
- Old: `(van Rooyen et al., 2015 †)` → New: `(van Rooyen et al., 2015, Eq. 2 and App. C)`
- Old: `Im and Li (2025 †) analyse finite-step preference optimisation under flips in linear models, with $(1-2\varepsilon)^2$ in the sample complexity.` → New: `Im and Li (2025, Thm 3.3) analyse finite-step training of GPO-family losses under label flips for a last-layer model on fixed features, with sample complexity growing as $1/(1-2\varepsilon)^2$.`
- Old: `Ren and Sutherland (2024, Prop. 1 †) give` → New: `Ren and Sutherland (2024, Prop. 1; DPO form Eq. 7) give`
- Old: `Im and Li (2024 †) relate` → New: `Im and Li (2024, Thm 4.1) relate`

**E5 (L291, Borda and BT paragraph).**
- Old: `Hamilton et al., 2023, §2.4, §3 †` → New: `Hamilton et al., 2023, §2.4, §3.1`
- Old: `(Bühlmann and Huber, 1963 ‡; Joe, 1988;` → New: `(Bühlmann and Huber, 1963; Joe, 1988;`
- Old: `Huber (1963 ‡) notes` → New: `Huber (1963) notes`
- Old: `Siththaranjan et al. (2024, Thm 3.1 †)` → New: `Siththaranjan et al. (2024, Thm 3.1)`
- Old: `Procaccia et al. (2025, Thm 2.3, 4.2 †) give weighted, cardinal versions` → New: `Procaccia et al. (2025, Thm 2.3, 4.2) give cardinal versions, weighted by alternative`
- Old: `Shirali et al. (2025, Prop. 4.2, §4.3 †) state it for DPO and IPO` → New: `Shirali et al. (2025, Prop. 4.2 and the remark after it) state it for DPO and IPO, and note (§4.3) that the target depends on the pair-sampling distribution`
- Old: `Gölz et al. (2025, §3.1 †) use it.` → New: `Gölz et al. (2025, §3.1) use it.`

**E6 (L67, Proof idea; credit the classical triangle argument).**
- Old: `Distributions with equal Borda vectors differ by cycle flows (Jiang et al., 2011 ‡);`
- New: `Distributions with equal Borda vectors differ by cycle flows (Jiang et al., 2011); the same triangle construction gives the classical likelihood case (Hamilton et al., 2023, §2.4, after Bühlmann and Huber, 1963);`

**E7 (L37, L90, L293, GPO Taylor).**
- L37 old: `implicit in GPO (Tang et al., 2024 ‡)` → new: `implicit in GPO (Tang et al., 2024, §4.1)`
- L37 old: `(Bühlmann and Huber, 1963 ‡)` → new: `(Bühlmann and Huber, 1963)`
- L90 old: `(Bühlmann and Huber, 1963 ‡; Huber, 1963 ‡); GPO's Taylor expansion around zero margin (Tang et al., 2024 ‡) implies the second-order statement`
- L90 new: `(Bühlmann and Huber, 1963; Huber, 1963); GPO's Taylor expansion around zero margin (Tang et al., 2024, §4.1, App. B.2) implies the second-order statement, though they do not state it`

**E8 (L293).**
- Old: `Azar et al. (2023, Eq. 8 †)` → New: `Azar et al. (2023, Eqs. 8 and 17)`
- Old: `An et al. (2026, Table 1 †)` → New: `An et al. (2026, Table 1)`. Apply the same change at L88.
- Old: `Jiang et al. (2011 ‡)` → New: `Jiang et al. (2011)`
- Old: `Rajkumar and Agarwal (2014 ‡) and the ranking-calibration literature were searched but not read.` → New: `Rajkumar and Agarwal (2014, Thm 16) show that BTL maximum likelihood recovers the Borda-optimal ranking under a low-noise condition, an ordinal statement for unrestricted scores.`

**E9 (L299).**
- Old: `Gopalan et al. (2025, Prop. 1, 3, 9 †)` → New: `Gopalan et al. (2025, Prop. 1, 3, 9)`
- Old: `Shi et al. (2025, Prop. 3 †)` → New: `Shi et al. (2025, Prop. 3)`
- Old: `Park et al. (2024, §4.6 †)` → New: `Park et al. (2024, §4.6)`
- Old: `Singhal et al. (2023 ‡), Dubois et al. (2024 ‡), Huang et al. (2024 ‡), SimPO, LD-DPO and SamPO (‡)` → New: `Singhal et al. (2023), Dubois et al. (2024), Huang et al. (2024), SimPO (Meng et al., 2024), LD-DPO (Liu et al., 2024) and SamPO (Lu et al., 2024)`
- L114: drop the † after `Prop. 9` and after `Prop. 3`.

**E10 (Table 1 caption, L73).**
- Old: `**Table 1. Catalogue.** Loss forms follow the cited papers (†).`
- New: `**Table 1. Catalogue.** Loss forms follow the cited papers (GPO Table 1; Park et al. Eq. 9; Chowdhury et al. Eqs. 11–12; Azar et al. Eq. 17; Zhao et al. Eq. 4; Liang et al. Eq. 11; Meng et al. Eq. 6).`

**E11 (L315, Limitations).**
- Old: `- Citations marked (†) are unverified against PDFs; a systematic database sweep is still open.`
- New: `- Theorem, section and equation numbers of cited papers were checked against the full texts on 2026-12-22; the two 1963 papers were checked from their first pages and Hamilton et al.'s reproduction.` Add one sentence summarising the novelty sweep from §5.
- Also update the header comment (lines 7–10) and the References preamble (L319), which still describe † and ‡ as open.

**E12 (Reference list).** Replace the following entries.
- `- LD-DPO. arXiv:2409.06411, 2024. (‡; authors to be filled in)` → `- Liu, Bai, Han, Weng, Xu, Cao, Wang, Cai. Length Desensitization in Direct Preference Optimization (LD-DPO). arXiv:2409.06411, 2024.`
- `- SamPO. arXiv:2406.10957, 2024. (‡; authors to be filled in)` → `- Lu, Li, An, Zhao, He, Yin, Sun. Eliminating Biased Length Reliance of Direct Preference Optimization via Down-Sampled KL Divergence (SamPO). EMNLP 2024. arXiv:2406.10957.`
- `- Mitchell. A note on DPO with noisy preferences (cDPO). 2023. (‡; cited via Chowdhury et al.)` → `- Mitchell. A note on DPO with noisy preferences & relationship to IPO (cDPO). Technical note, 2023. https://ericmitchell.ai/cdpo.pdf.`
- `- Park, Rafailov, Ermon, Finn. Disentangling Length from Quality in DPO (R-DPO). arXiv:2403.19159, 2024.` → `- Park, Rafailov, Ermon, Finn. Disentangling Length from Quality in Direct Preference Optimization (R-DPO). Findings of ACL 2024, 4998–5017. arXiv:2403.19159.`
- `- Bühlmann, Huber. Pairwise comparison and ranking in tournaments. *Ann. Math. Statist.* 34:501–510, 1963. (‡)` → `… 34(2):501–510, 1963.` (drop ‡)
- `- Huber. Pairwise comparison and ranking: optimum properties of the row sum procedure. *Ann. Math. Statist.* 34:511–520, 1963. (‡; title from a search summary)` → `… 34(2):511–520, 1963.`
- `- Jiang, Lim, Yao, Ye. Statistical ranking and combinatorial Hodge theory. arXiv:0811.1067. (‡)` → `- Jiang, Lim, Yao, Ye. Statistical ranking and combinatorial Hodge theory. *Math. Program.* 127(1):203–244, 2011. arXiv:0811.1067.`
- `- Duchi, Mackey, Jordan. The asymptotics of ranking algorithms. arXiv:1204.1688.` → `… *Ann. Statist.* 41(5):2292–2323, 2013. arXiv:1204.1688.`
- `- Rafailov et al. Direct Preference Optimization. arXiv:2305.18290, 2023. (‡; id from memory)` → `- Rafailov et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023. arXiv:2305.18290.`
- `- Rajkumar, Agarwal. A statistical convergence perspective of algorithms for rank aggregation from pairwise data. ICML 2014. (‡; title from memory)` → `… ICML 2014, PMLR 32(1):118–126.`
- Chidambaram: keep one id and the full title: `Direct Preference Optimization With Unobserved Preference Heterogeneity: The Necessity of Ternary Preferences. arXiv:2405.15065, 2024 (v2 2025).`
- Remove the remaining ‡ and † markers: Dubois, Huang, Singhal, Siththaranjan, Im & Li ×2, Ren & Sutherland, van Rooyen.
- Optionally complete the truncated titles listed in §2: An, Chowdhury, Dubois, Gölz, Liang, Meng, Siththaranjan, Tang, Xiao, Zhao. Add venues for the published papers.
- Fix the alphabetical order: Im & Li after Huber/Huang; Rafailov before Rajkumar before Ren.

**E13 (new citations from the novelty sweep; narrow the twin claim).**
- **§2, end of "Distance from BT and the twin".**
  - Old: `It is the maximum-entropy distribution with those scores (Joe, 1988), and ε equals the mean entropy gap $H(Q)-H(P)$ (Appendix A).`
  - New: `It is the maximum-entropy distribution with those scores (Joe, 1988), and ε equals the mean entropy gap $H(Q)-H(P)$ (Appendix A). Pukdee et al. (2026, §7.5, App. D.4) build the reverse construction for BT reward learning: they perturb a BT distribution by zero-row-sum 3-cycle circulations, which keeps its BT projection, and the learned reward converges to the same target.`
- **L291, end of the "Borda and BT" paragraph.**
  - Old: `Writing the identity at every θ for any class (Corollary 1) is immediate; we claim only its consequence and the twin control.`
  - New: `Holliday et al. (2026, Prop. 2.4, 2.8) relate DPO's optimum to Borda scores as a probabilistic voting rule. Writing the identity at every θ for any class (Corollary 1) is immediate; we claim only its consequence and the twin control for DPO on an LLM, of which Pukdee et al. (2026) give the reward-model analogue.`
- **L295, after the Wills sentence.** Add: `Liu et al. (2026, SHPO) note that DPO's pairwise score is a gradient flow and cannot represent the curl component.`
- **§3.5 or L297 (optional).** Add: `Xu et al. (2026) report that label noise bounds DPO's margins.`
- **Reference list.** Add the following.
  - `- Holliday, Lesnikowski, Maura-Rivero. An Axiomatic Analysis of DPO and NLHF as Reference-Dependent Probabilistic Voting Rules. NeurIPS 2026. arXiv:2611.39371.`
  - `- Liu, Ma, Xing, Yu. Sparse Hodge Preference Optimization: Fine-Tuning Language Models toward Alignment beyond Transitive Preferences. arXiv:2611.30135, 2026.`
  - `- Pukdee, Balcan, Ravikumar. What Does Preference Learning Recover from Pairwise Comparison Data? ICML 2026. arXiv:2602.10286.`
  - Optional: `- Xu, Seyfioglu, Bouyarmane. Margin Dynamics for Large Language Model Alignment. arXiv:2611.21766, 2026.`
- **Abstract and contribution 1.** Neither claims "first", so no change is strictly needed. If a "to our knowledge" sentence is added anywhere, it should cover only the DPO/LLM twin, Theorem A's iff and cubic order, and Corollary 1's every-θ, any-class form.
- **The LaTeX copy.** After draft.md is updated, mirror the changes in paper/latex/ (not touched here).
