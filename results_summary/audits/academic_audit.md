# Academic Audit

## Scope

This audit covers the three source drafts:

- `Draft/01 - Introduction and literature review - return prediction and ML in Vietnam.md`
- `Draft/02 - Methodology.md`
- `Draft/03 - Analysis and findings - Vietnam ML return prediction.md`

The markdown notes remain source material only. The LaTeX draft should absorb the valid argument, remove duplication, and replace weak or malformed citations.

## Main argument holes

1. The study question is scientifically valid, but the reason for the exact design is repeated instead of stated once.
   The LaTeX introduction should state the logic in one chain: Vietnam is an external-validity test of the Kelly-Xiu return-prediction program; the study therefore uses a curated characteristic panel, strict rolling out-of-sample evaluation, and a marginal baseline-versus-macro comparison.

2. The current drafts over-repeat the Kelly-Xiu framing.
   The introduction, methodology, and results all restate weak-signal, high-dimensional, out-of-sample logic. In the LaTeX draft this should appear once in the introduction, once in compressed operational form in methodology, and then only as interpretation in the results.

3. The methodology is still longer than it needs to be for the main paper.
   The model-family exposition should stay brief in the main text. Estimator equations, robust-loss details, and feature-importance mechanics belong in the appendix.

4. The results note needs a clearer literature-comparison structure.
   The current discussion has the right direction but it should explicitly separate:
   - what matches the Kelly/Xiu evidence
   - what differs from larger-market or more complex-model evidence
   - what matches Vietnam or emerging-market evidence
   - what should remain a cautious interpretation rather than a claim

5. The current drafts mix strong references with placeholder-style or low-signal references.
   The LaTeX draft should rely on the strongest local papers first: Gu, Kelly, and Xiu; Kelly and Xiu; Giglio, Kelly, and Xiu; Kelly, Pruitt, and Su; Feng, Giglio, and Xiu; Huang, Liu, and Shu; Hoang and Phan; Rouwenhorst; Cakici, Tang, and Yan; Liu, Stambaugh, and Yuan.

## Citation-specific findings

1. `Giglio, Kelly, and Xiu (2022)` should be kept, but the DOI in the markdown drafts is wrong.
   Use the published Annual Review DOI `10.1146/annurev-financial-101521-104735`, not the incorrect placeholder DOI currently in the notes.

2. `Kelly and Xiu (2023)` should be kept, but the citation should point to the published Foundations and Trends version, not the draft SSRN link.
   Use `10.1561/0500000064`.

3. `Ryan et al. (2021)` can remain, but only as a secondary Vietnam comparison.
   It is useful as a local factor-model application, but it should not carry the main empirical comparison. That role should stay with `Huang, Liu, and Shu (2023)` and `Hoang and Phan (2019)`.

4. `Huang, Liu, and Shu (2023)` should be one of the main Vietnam comparison papers.
   Its conclusion is directly relevant to the current results: size is important in Vietnam and earnings-to-price subsumes other value measures.

5. `Hoang and Phan (2019)` is a valid local supporting reference.
   It is appropriate when the text makes a narrow claim that liquidity is priced in Vietnam. It should not be stretched beyond that result.

6. `Liu, Stambaugh, and Yuan (2019)` should be added in the intro and discussion.
   It is a strong Journal of Financial Economics paper that helps interpret why Asian-market value structure may differ from standard U.S. Fama-French implementations, especially where earnings-price becomes more informative than book-to-market.

7. The broader ML-in-finance paragraph should keep `Deep Learning in Asset Pricing` and `Predicting Returns with Text Data`, but only as contextual branches.
   They should not crowd out the characteristic-based return-prediction spine of the study.

## Writing guidance for the LaTeX draft

1. Use a scientist-style sentence structure.
   Lead with the claim, then the reason, then the citation. Avoid meta-writing phrases such as "this matters" or "the point is".

2. Keep the introduction cumulative.
   Classical benchmark -> predictor proliferation -> ML as a disciplined response -> why Vietnam is a real test -> exact contribution.

3. Keep the methodology operational.
   Define the predictive object, curated predictor design, rolling split, model menu, and evaluation objects. Push the rest to appendices.

4. Keep the results exhibit-led.
   Each paragraph should interpret a table or figure, not repeat the chapter structure.

5. Use cautious verbs in comparative statements.
   Prefer `aligns with`, `is consistent with`, `differs from`, `suggests`, and `does not support a strong claim that` over stronger causal or universal language.
