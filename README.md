# Komatsu HD785-7 Diagnostic & Recovery Console (FDR)

Flight Data Recorder (FDR) analytics dashboard for haulage operations.

## What it does
Upload a SQLite `.db` export, click **Load / Refresh**, and the app renders five
analysis tabs (Operational Truth, Loss Ledger, Recovery Simulator, Queue Transition
Model, Safety & Export). On every load it builds a report bundle (CSV/JSON) in
memory and offers a ZIP download; nothing is written to the server filesystem.

## Run locally
```bash
pip install -r requirements.txt
streamlit run komatsu_plm_optimizer-v8.02.py
```

## Deploy (Streamlit Community Cloud)
1. Push this repository to GitHub.
2. Go to https://share.streamlit.io -> **Create app**.
3. Select the repo/branch and set the main file to `komatsu_plm_optimizer-v8.02.py`.
4. Advanced settings -> Python **3.11** -> **Deploy**.

## Notes
- No database is bundled. Visitors upload their own `.db` file.
- Reports are saved as a single ZIP via **Download all reports (ZIP)**, which works
  in any browser and needs no native desktop dialog on the server.
- The cloud filesystem is ephemeral: generated reports regenerate on each load.
