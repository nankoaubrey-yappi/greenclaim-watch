# GreenClaim Watch: AI PoC (Semester 1)

Detects environmental claims in text. A transparent rule layer (separate, `src/rules.py` to come) scores greenwashing risk.
The model detects **claims**, not greenwashing.

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/baseline.py          # validation metrics -> outputs/baseline_validation.json
python src/finetune.py          # validation metrics -> outputs/transformer_validation.json
# Only once, at the very end:
python src/baseline.py --final
python src/finetune.py --final
```
Seed: 42 (`src/config.py`). Success thresholds are fixed in `src/config.py` before running.

## Built vs reused
- Reused: dataset, pretrained model, scikit-learn / Transformers.
- Built: pipeline, evaluation, error taxonomy, rule engine, prototype integration.

## GenAI use declaration
Claude (Anthropic) used for planning and code scaffolding. Add every other tool and what it was used for.

## Responsible AI
See `docs/DATA_CARD.md`. Add: bias, privacy/GDPR, robustness, mitigations (done in S1 vs planned for S2).
