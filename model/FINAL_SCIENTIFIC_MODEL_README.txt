FINAL SCIENTIFIC MODEL
============================================================

Use this model as the single complete scientific model:
FINAL_SCIENTIFIC_MODEL_FULL_ENGINEERING.cbm

Equivalent aliases:
FINAL_MODEL_FOR_PYSR_NSGAIII.cbm
FINAL_MODEL_FOR_ADVANCED_GUI.cbm

Prediction target:
Ptest(kN), obtained as np.expm1(model.predict(X)).

Training data:
All valid experimental samples: n = 1037.

Feature list:
- L(mm)
- t(mm)
- h(mm)
- b(mm)
- h_b (mm)
- b_b(mm)
- Area(mm)2
- FS (mm)
- Py(kN)
- Fy(Mpa)
- E(Mpa)
- KL/rb
- a/ri
- (KL/rb)m
- fcre (Mpa)
- Pcre (kN)
- λc_b
- fne_b
- Pne_b
- f(crl,crd)_s (Mpa)
- P(crl,crd)_s
- λ(crl,crd)_s
- PDSM_s(kN)
- Lcrl_s
- f(crl,crd)_ms (Mpa)
- P(crl,crd)_ms
- λ(crl,crd)_ms
- PDSM_ms(kN)
- P(crl,crd)_b
- Lcrl_b
- λ(crl,crd)_b
- PDSM_b (kN)
- Section_Types
- Sections_Category
- BC
- Failure Mode_S
- CFM
- Failure Mode_b

Scientific interpretation:
This is an engineering-augmented CatBoost model. It uses geometry, material properties, slenderness, buckling, and DSM-derived variables. For PySR / NSGA-III, the extracted equation will approximate this design-informed teacher model.
