# End-to-End Verification Log

Command run from repository root on main branch:

``text

$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16


$ python scripts/partA_clean_and_audit.py
Cleaned row count: 11960
Outlier flags -> train: 124 / 9568, test: 30 / 2392
Max abs diff (NumPy vs pandas): 1.421e-14
Wrote reports/partA_data_audit.md and Part A datasets.


$ python scripts/partB_eta.py
Linear design matrix rank (with intercept): 33 / 33
Saved models\eta_pipeline.joblib (0.09 MB) | Test RMSE: 4.9673
Wrote reports\partB_eta_model.md and experiments\experiment_log.csv


$ python scripts/partB_cancel.py
Leaky model test ROC-AUC: 0.9980
Hand vs lib metrics verified -> prec=0.6500, rec=0.0828, f1=0.1469
Saved models\cancel_pipeline.joblib (0.00 MB) and models\cancel_threshold.json
Wrote reports\partB_cancel_risk.md


$ python scripts/partB_neural.py
Parameter count -> formula: 4737, actual: 4737
Checkpoint reload max logit diff: 0.000e+00 (best epoch: 10)
Wrote reports\partB_neural_challenger.md and models\cancel_mlp.pt


$ python scripts/partC_customer_intelligence.py
Sparsity: 0.9178 | Global RMSE: 1.1751 | Item-CF RMSE: 1.0055
Top-5 user 1: [(71, 2.469076), (58, 2.343936), (56, 2.288605), (46, 2.282392), (6, 2.278685)]
Top-5 user 2: [(42, 4.781524), (68, 4.723649), (10, 4.698831), (8, 4.680101), (59, 4.644614)]
Top-5 user 3: [(1, 4.0), (11, 4.0), (12, 4.0), (13, 4.0), (14, 4.0)]
Wrote reports\partC_customer_intelligence.md


$ python scripts/partD_build_index.py
Indexed docs: 18 | dim: 384 | embedder: sentence_transformers:sentence-transformers/all-MiniLM-L6-v2
Max length -> raw text: 130, indexed string: 142, chunks per doc: {1}
Metadata filter query (category='RF'):
  - ZPOL-RF-01 (cos_sim=0.5621): ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.
  - ZPOL-RF-02 (cos_sim=0.5608): ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.


$ python scripts/partD_support_assistant.py
Triage -> Zero-shot acc=0.3500 (inv=0.00), Few-shot acc=0.8600 (inv=0.00)
Wrote reports\partD_support_assistant.md


$ python tests/api_checks.py
All API checks passed successfully.


$ python scripts/partE_mlops_and_fairness.py
Release gates passed: {'eta_file_mb': 0.0947, 'cancel_file_mb': 0.0037, 'eta_test_rmse': 4.9673, 'eta_gain_vs_baseline_pct': 66.32, 'cancel_test_pr_auc': 0.3362, 'cancel_no_skill_pr_auc': 0.0656, 'cancel_opt_cost_per_1000': 5261.29, 'cancel_zero_flag_cost_per_1000': 7876.25}
Wrote reports\partE_serving_and_responsible_ai.md

``
