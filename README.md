# Smart Spray Helper (tomato)

Tomato-leaf photo tool: shows the disease, how bad it is (% leaf area),
which parts of a field to spray, pesticide saved vs spraying everything,
and official advice with its source.

The demo has two tabs:
1. **Single leaf** - upload or pick a curated demo, see Spray / Skip /
   Check closer / No plant found, Grad-CAM, and source-linked RAG advice.
2. **Field plan (3x3)** - a virtual nine-leaf field and a real field photo,
   a spray map, close-up confirmation, route comparison, weather check,
   and a downloadable spray plan.

## Install (demo only)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For RAG hybrid search / index building, also install
`pip install -r requirements-rag.txt`. For training extras, use
`pip install -r requirements-train.txt`.

## Data (optional; only for training)
```bash
kaggle datasets download -d kaustubhb999/tomatoleaf -p data --unzip
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset data/plantdoc
```

## Train
```bash
python train.py
```

## Run
```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Open the one-click deploy link:
   https://share.streamlit.io/deploy?repository=sudikshasaanvi-cell/spray-helper&branch=main&mainModule=app.py
2. Sign in with GitHub.
3. Use `app.py` as the main file and deploy.
4. If the default Python version fails, choose Python 3.13 in Advanced settings.

`requirements.txt` contains only the runtime packages, so the deployment
does not install training or Qdrant dependencies.

### Why not Vercel?
Streamlit needs a persistent Python server and WebSocket connection.
Vercel Functions cut WebSocket sessions off after 5 minutes on Hobby, and
the TensorFlow image is too heavy for a reliable demo. Streamlit Community
Cloud is the supported host for this app.

## Demo check
```bash
python demo_check.py
```
Runs both field demos headlessly and confirms Demo 1 has all four result
words and all three priorities.

## Limitations
- Severity is colour-based; works best on plain-background single-leaf photos.
- Field accuracy much lower than lab (domain shift); the real field demo
  currently marks all nine squares Spray.
- Weather rules from US/Canadian extension guidance; product label overrides.
- Advice only from docs/ files; no match -> "Ask your agriculture officer."
- Leaf Mold has no section in docs/, so it shows the honest fallback.

## Dataset citations
- PlantVillage: Hughes and Salathe, arXiv 1511.08060
- PlantDoc: Singh et al., arXiv 1911.10317, CC BY 4.0

## Sources
- TNAU Agritech Portal tomato disease pages
- NIPHM tomato IPM package: https://niphm.gov.in/IPMPackages/Tomato.pdf
- Spray weather guidance: VT ENTO-453, Ontario spray applications page
