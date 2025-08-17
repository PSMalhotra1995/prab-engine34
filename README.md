
# PRAB v34 — CUH Neurosurgery

**What’s in v34 (based on v20 behaviour + fixes):**
- Initial phase: summary only; **Missing Info** only if engine triggers; benign SDH guard.
- Final phase: summary + **Triage Status – 🔴/🟠/🟢** + **concise PRAB-style plan** (neutral).
- Robust **Age/Sex extraction** (won’t misread GCS 15 as “Age 15”).
- **Imaging gating**: never say “Core information present” without a proper radiology report (unless benign SDH guard applies).
- Enforced blank line after **Imaging summary**.
- UI shows “Reply with missing info” only when it was actually asked for.

## Run
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
