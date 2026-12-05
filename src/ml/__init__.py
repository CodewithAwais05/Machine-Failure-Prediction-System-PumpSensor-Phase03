"""Phase 02: scikit-learn machine-learning backend for the pump failure project.

Modules (one responsibility each):
    settings      - TrainConfig (all tunable options, defaults from src.config)
    data          - load / validate Phase-01 output, feature discovery, split
    transformers  - custom scikit-learn transformers
    pipelines     - ColumnTransformer + Pipeline construction
    models        - classifier registry and hyper-parameter search spaces
    search        - cross-validation and Grid/Randomized search
    evaluate      - metrics and decision-threshold selection
    persist       - joblib artifact + JSON metadata (save / safe load)
    predict       - single-reading and CSV batch inference
    train         - orchestration + command-line entry point
"""
