"""Smart Spray Helper - final two-tab demo.

Run: streamlit run app.py

Every decision comes from the same pipeline:
    gate -> classify -> decision -> severity (only for Spray / Check closer)
"""
import hashlib
import html
import re
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import decision
import field_sim
import gate
import pipeline
import predict
import rag
from weather_rules import check_weather

st.set_page_config(page_title="Smart Spray Helper", layout="wide")

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-size: 18px; }
    .block-container { padding-top: 2rem; }
    .card {
        background: #F7FAF5; border: 1px solid #DDE8D6; border-radius: 16px;
        padding: 18px 20px; margin: 8px 0;
    }
    .banner {
        border-radius: 16px; padding: 22px; font-size: 26px; font-weight: 700;
        text-align: center; margin: 8px 0;
    }
    .banner-green { background: #C8E6C9; color: #1B5E20; }
    .banner-red { background: #FFCDD2; color: #B71C1C; }
    .banner-amber { background: #FFF3CD; color: #7A4F01; }
    .banner-blue { background: #E3F2FD; color: #0D47A1; }
    .small-note { color: #4E5D4A; font-size: 15px; }
    </style>
    """,
    unsafe_allow_html=True,
)

DEMO = Path("samples/demo")
SINGLE_DIR = DEMO / "single"
CLOSEUP_DIR = DEMO / "closeups"
FIELD_DEMO_1 = DEMO / "field_9leaves.png"
FIELD_DEMO_2 = DEMO / "field_photo.png"
MANIFEST = DEMO / "demo_manifest.csv"

BANNER_CSS = {
    "Spray": "banner-red",
    "Check closer": "banner-amber",
    "Skip": "banner-green",
    "No plant found": "banner-blue",
}
BGR = {
    "Spray": (60, 60, 220),
    "Skip": (80, 180, 80),
    "Check closer": (0, 180, 255),
    "No plant found": (160, 160, 160),
}
LEVEL_PRIORITY = {"Severe": "Urgent", "Moderate": "Soon", "Mild": "Monitor"}
DOSE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ml|g|kg|l|litre|liter|ha|acre)\b"
    r"|\b\d+(?:\.\d+)?\s*%"
    r"|\bdose\b|\bdosage\b|@\s*\d",
    re.IGNORECASE,
)


@st.cache_resource
def _load_models():
    return predict.load()


with st.spinner("Loading the tomato model..."):
    model, class_names = _load_models()


def _decode(data):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("bad image")
    return img


def _read_bytes(path):
    return Path(path).read_bytes()


def _clean(name):
    if not name:
        return ""
    return str(name).split("___")[-1].replace("_", " ").strip()


def _priority(action, level):
    if action != "Spray" or not config.SHOW_LEVELS:
        return ""
    return LEVEL_PRIORITY.get(level, "")


def _banner(action, headline, reason):
    css = BANNER_CSS.get(action, "banner-blue")
    st.markdown(f"<div class='banner {css}'>{html.escape(headline)}</div>",
                unsafe_allow_html=True)
    st.markdown(f"**Why:** {reason}")


def _safe_advice(text):
    """Keep the guide text, but never show a dose line."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    kept = [p.strip() for p in parts if p.strip() and not DOSE_RE.search(p)]
    return " ".join(kept).strip()


def _advice_card(class_name):
    advice = rag.advice_for(class_name)
    if not advice:
        st.info("**RAG advice:** no guide section in `docs/` for this "
                "disease yet. Ask your agriculture officer.")
        return
    text = _safe_advice(advice[0].get("text", ""))
    if not text:
        st.info("**RAG advice:** the guide section had no safe excerpt to "
                "show. Ask your agriculture officer.")
        return
    source = advice[0].get("source", "")
    with st.container(border=True):
        st.markdown("**RAG advice from the crop guide**")
        st.markdown(text.replace("\n", "  \n"))
        if source.startswith("http"):
            st.markdown(f"Source: [{source}]({source})")
        else:
            st.caption(f"Source: {source}")
        st.caption("Retrieved from `docs/`. Follow the dose on your product label.")


def _single_result(img):
    return pipeline.analyze(img)


def _analyze_grid(img, rows=3, cols=3):
    h, w = img.shape[:2]
    cells = []
    for r in range(rows):
        for c in range(cols):
            x0 = round(c * w / cols)
            x1 = round((c + 1) * w / cols)
            y0 = round(r * h / rows)
            y1 = round((r + 1) * h / rows)
            tile = img[y0:y1, x0:x1]
            res = _single_result(tile)
            sev = res.get("severity") or {}
            level = (sev.get("level")
                     if config.SHOW_LEVELS and res.get("show_levels") else None)
            cells.append({
                "name": chr(ord("A") + r) + str(c + 1),
                "row": r, "col": c, "bbox": (x0, y0, x1, y1),
                "action": res["action"],
                "priority": _priority(res["action"], level),
                "reason": res["reason"],
                "class_name": res.get("class_name"),
                "display_class": res.get("display_class") or "",
                "confidence": res.get("confidence"),
                "affected_score": res.get("affected_score"),
                "plant_fraction": res.get("plant_fraction", 0.0),
                "severity_pct": sev.get("pct"),
                "level": level,
                "severity_text": res.get("severity_text"),
                "class_index": res.get("class_index"),
                "explain_img": tile,
                "confirmed_by_closeup": False,
                "closeup_name": None,
            })
    return cells


def _grid_from_cells(cells):
    grid = []
    for r in range(3):
        row = []
        for c in range(3):
            cell = next(x for x in cells if x["row"] == r and x["col"] == c)
            if cell["action"] == "Spray":
                row.append(("infected", cell.get("level")))
            elif cell["action"] == "Check closer":
                row.append(("retake", None))
            else:
                row.append(("healthy", None))
        grid.append(row)
    return grid


def _short_action(action):
    return {"No plant found": "No plant"}.get(action, action)


def _draw_field(img, cells):
    """Translucent square colours and one short label per square."""
    out = img.copy()
    overlay = img.copy()
    for cell in cells:
        x0, y0, x1, y1 = cell["bbox"]
        cv2.rectangle(overlay, (x0, y0), (x1, y1),
                      BGR.get(cell["action"], (180, 180, 180)), -1)
    out = cv2.addWeighted(overlay, 0.30, out, 0.70, 0)

    h, w = out.shape[:2]
    for r in range(1, 3):
        cv2.line(out, (0, round(r * h / 3)), (w, round(r * h / 3)),
                 (255, 255, 255), 2)
    for c in range(1, 3):
        cv2.line(out, (round(c * w / 3), 0), (round(c * w / 3), h),
                 (255, 255, 255), 2)

    for cell in cells:
        x0, y0, x1, y1 = cell["bbox"]
        label = f"{cell['name']} {_short_action(cell['action'])}"
        if cell["action"] == "Spray" and cell.get("priority"):
            label += f" - {cell['priority']}"
        if cell.get("confirmed_by_closeup"):
            label += " *"
        font = 0.52 if (x1 - x0) < 380 else 0.68
        pos = (x0 + 8, y0 + 24)
        cv2.putText(out, label, pos, cv2.FONT_HERSHEY_SIMPLEX, font,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, label, pos, cv2.FONT_HERSHEY_SIMPLEX, font,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _cells_table(cells):
    rows = []
    for c in cells:
        rows.append({
            "square": c["name"],
            "decision": c["action"],
            "priority": c.get("priority") or "-",
            "disease": _clean(c.get("class_name")) or "-",
            "confidence": (f"{c['confidence'] * 100:.0f}%"
                           if c.get("confidence") is not None else "-"),
            "severity %": (c.get("severity_pct")
                           if c.get("severity_pct") is not None else "-"),
            "plant %": round(100 * c.get("plant_fraction", 0), 1),
            "close-up": ("yes" if c.get("confirmed_by_closeup") else "-"),
        })
    return pd.DataFrame(rows)


def _closeup_files():
    return sorted(CLOSEUP_DIR.glob("*.png"))


def _apply_closeup(cell, result, source_name, explain_img=None):
    sev = result.get("severity") or {}
    level = (sev.get("level")
             if config.SHOW_LEVELS and result.get("show_levels") else None)
    cell.update({
        "action": result["action"],
        "priority": _priority(result["action"], level),
        "reason": f"{result['reason']} (close-up: {source_name})",
        "class_name": result.get("class_name"),
        "display_class": result.get("display_class") or "",
        "confidence": result.get("confidence"),
        "affected_score": result.get("affected_score"),
        "plant_fraction": result.get("plant_fraction", 0.0),
        "severity_pct": sev.get("pct"),
        "level": level,
        "severity_text": result.get("severity_text"),
        "class_index": result.get("class_index"),
        "explain_img": (explain_img if explain_img is not None
                        else cell.get("explain_img")),
        "confirmed_by_closeup": True,
        "closeup_name": source_name,
    })


def _set_weather(temp_c, humidity_pct, wind_kmh, rain_pct):
    st.session_state["wx_t"] = float(temp_c)
    st.session_state["wx_h"] = float(humidity_pct)
    st.session_state["wx_w"] = float(wind_kmh)
    st.session_state["wx_rain"] = float(rain_pct)


# ---------------------------------------------------------------- header
st.markdown("<h1 style='font-size:40px;'>🌿 Smart Spray Helper</h1>",
            unsafe_allow_html=True)
st.markdown("<p style='font-size:22px; color:#2E7D32;'><b>"
            "Take a photo. Know where to spray.</b></p>",
            unsafe_allow_html=True)

tab_leaf, tab_field = st.tabs(["1. Single leaf", "2. Field plan (3x3)"])


# ---------------------------------------------------------------- tab 1
with tab_leaf:
    st.subheader("Check one tomato leaf")
    up = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"],
                          key="single_upload")
    st.caption("Or load one of the curated demos:")
    demo_specs = [
        ("Healthy", "healthy"), ("Mild", "mild"),
        ("Moderate", "moderate"), ("Severe", "severe"),
        ("Blurry leaf", "blurry"), ("Sand (no plant)", "sand"),
    ]
    demo_cols = st.columns(6)
    for (label, key), col in zip(demo_specs, demo_cols):
        with col:
            if st.button(label, key=f"single_demo_{key}"):
                path = SINGLE_DIR / f"{key}.png"
                if path.exists():
                    st.session_state["single_bytes"] = path.read_bytes()
                    st.session_state["single_demo_label"] = label
                else:
                    st.warning(f"Demo image missing: {path}")
    st.caption("Curated demo set from held-out validation photos.")

    if up is not None:
        img_bytes = up.getvalue()
    else:
        img_bytes = st.session_state.get("single_bytes")

    if img_bytes is None:
        st.info("Upload a leaf photo or pick a demo to see the result.")
    else:
        try:
            img = _decode(img_bytes)
        except Exception:
            st.error("Could not read this photo. Please try another image.")
            st.stop()

        with st.spinner("Checking your leaf..."):
            try:
                r = _single_result(img)
            except Exception as exc:
                st.error(f"Could not analyse this photo: {exc}")
                st.stop()

        action = r["action"]
        level = None
        sev = r.get("severity") or {}
        if sev.get("pct") is not None and config.SHOW_LEVELS and r.get("show_levels"):
            level = sev.get("level")
        prio = _priority(action, level)
        headline = f"Spray - {prio}" if action == "Spray" and prio else action
        _banner(action, headline, r["reason"])

        if action != "No plant found":
            left, right = st.columns(2)
            with left:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                         caption="Original photo", width="stretch")
            with right:
                try:
                    _, gradcam = predict.gradcam(model, img,
                                                 r.get("class_index"))
                    st.image(cv2.cvtColor(gradcam, cv2.COLOR_BGR2RGB),
                             caption="Grad-CAM: where the AI looked "
                                     "(explanation, not a measurement)",
                             width="stretch")
                except Exception:
                    st.info("Grad-CAM could not be drawn for this photo.")

            disease = ("Healthy" if "healthy" in str(
                r.get("class_name", "")).lower()
                else (r.get("display_class") or "-"))
            conf_text = (f"{r['confidence'] * 100:.0f}%"
                         if r.get("confidence") is not None else "-")
            if action in ("Spray", "Check closer"):
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Disease", disease)
                with m2:
                    st.metric("Confidence", conf_text)
                with m3:
                    pct = sev.get("pct")
                    if pct is not None:
                        show_level = (level if config.SHOW_LEVELS
                                      and pct > 0 else None)
                        st.metric("Leaf area affected", f"{pct}%",
                                  show_level)
                    else:
                        st.metric("Leaf area affected", "-")
                if pct is not None and pct > 0:
                    if config.SHOW_LEVELS and level:
                        st.caption(f"{level}: about {pct}% of leaf area "
                                   f"(rough colour estimate).")
                    else:
                        st.caption(f"About {pct}% of leaf area "
                                   f"(rough colour estimate).")
                elif pct == 0:
                    st.caption("No visible lesion area; this photo needs a "
                               "closer look before any spray decision.")
            else:
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("Disease", disease)
                with m2:
                    st.metric("Confidence", conf_text)

            if action == "Spray":
                if r.get("class_name") and "healthy" not in str(
                        r["class_name"]).lower():
                    _advice_card(r["class_name"])
                else:
                    st.info("No disease advice for a healthy leaf.")
            elif action == "Check closer":
                st.info("No pesticide advice until a closer photo confirms "
                        "the problem.")
            elif action == "Skip":
                st.success("No disease detected; no spray needed.")

            with st.expander("How this was decided"):
                thresholds = decision.load_thresholds()
                g = gate.check(img)
                score = r.get("affected_score")
                score_text = (f"{score * 100:.1f}%"
                              if score is not None else "-")
                conf = r.get("confidence")
                conf_text = (f"{conf * 100:.0f}%"
                             if conf is not None else "-")
                st.write(f"- Plant fraction: "
                         f"{g['plant_fraction'] * 100:.1f}% "
                         f"(needs {gate.PLANT_MIN * 100:.0f}%).")
                st.write(f"- Disease score (1 - P(healthy)): {score_text}")
                st.write(f"- Skip threshold (T_LOW): "
                         f"{thresholds['t_low'] * 100:.2f}%")
                st.write(f"- Spray threshold (T_SPRAY): "
                         f"{thresholds['t_spray'] * 100:.2f}%")
                st.write(f"- Top guess confidence: {conf_text} "
                         f"(minimum {config.CONF_MIN * 100:.0f}%).")
                st.write(f"- Decision reason: {r['reason']}")
                st.caption(f"Thresholds come from validation only: "
                           f"{thresholds['source']}.")
        else:
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                     caption="The plant gate stopped this photo.",
                     width="stretch")
            with st.expander("How this was decided"):
                g = gate.check(img)
                st.write(f"- Plant fraction: {g['plant_fraction'] * 100:.1f}% "
                         f"(needs {gate.PLANT_MIN * 100:.0f}%).")
                st.write(f"- Gate reason: {g['reason']}")
                st.caption("Soil, sand, sky and walls are not treated as disease.")


# ---------------------------------------------------------------- tab 2
with tab_field:
    st.subheader("Plan a 3×3 field square")
    source = st.radio(
        "Field photo",
        ["Demo 1: virtual field (9 different leaves)",
         "Demo 2: real field photo (scouting)",
         "Upload your own"],
        horizontal=True, key="field_source",
    )

    field_bytes = None
    if source.startswith("Demo 1"):
        if FIELD_DEMO_1.exists():
            field_bytes = _read_bytes(FIELD_DEMO_1)
            st.caption("Curated demo set from held-out validation photos.")
        else:
            st.warning("Demo 1 image is missing. Run make_demo_set.py.")
    elif source.startswith("Demo 2"):
        if FIELD_DEMO_2.exists():
            field_bytes = _read_bytes(FIELD_DEMO_2)
            st.caption("Wide photos are for scouting only. Squares marked "
                       "Check closer need a close-up.")
        else:
            st.warning("Demo 2 image is missing. Run make_demo_set.py.")
    else:
        up_field = st.file_uploader(
            "Upload a field photo", type=["jpg", "jpeg", "png"],
            key="field_upload")
        if up_field is not None:
            field_bytes = up_field.getvalue()

    with st.expander("Assumptions (assumptions, not measurements)"):
        a1, a2, a3 = st.columns(3)
        with a1:
            sec_move = st.number_input("Seconds to move across one square",
                                       min_value=1, max_value=120, value=10,
                                       step=1, key="field_move")
        with a2:
            sec_spray = st.number_input("Seconds to spray one square",
                                        min_value=1, max_value=300, value=15,
                                        step=1, key="field_spray")
        with a3:
            litres_per_square = st.number_input(
                "Litres per sprayed square (full label dose)",
                min_value=0.05, max_value=5.0, value=0.5, step=0.05,
                key="field_litres")
        price_text = st.text_input("Price per litre (optional)", value="",
                                   placeholder="Leave blank to hide money saved",
                                   key="field_price")
        price = None
        if price_text.strip():
            try:
                price = float(price_text)
            except ValueError:
                st.warning("Price must be a number; money saved is hidden.")
        st.caption("These are assumptions, not measurements. Every sprayed "
                   "square gets the full label dose; severity only sets "
                   "priority.")

    with st.expander("Weather check"):
        b1, b2, b3 = st.columns(3)
        b1.button("Calm morning", key="wx_calm",
                  on_click=_set_weather, args=(24.0, 65.0, 6.0, 5.0))
        b2.button("Windy afternoon", key="wx_windy",
                  on_click=_set_weather, args=(30.0, 50.0, 22.0, 10.0))
        b3.button("Hot and dry", key="wx_hot",
                  on_click=_set_weather, args=(34.0, 30.0, 8.0, 0.0))
        w1, w2, w3, w4 = st.columns(4)
        with w1:
            temp_c = st.number_input("Temperature (C)", min_value=-10.0,
                                     max_value=55.0, value=28.0, step=1.0,
                                     key="wx_t")
        with w2:
            humidity = st.number_input("Humidity (%)", min_value=0.0,
                                       max_value=100.0, value=55.0, step=1.0,
                                       key="wx_h")
        with w3:
            wind = st.number_input("Wind (km/h)", min_value=0.0,
                                   max_value=100.0, value=8.0, step=1.0,
                                   key="wx_w")
        with w4:
            rain = st.number_input("Rain chance (%)", min_value=0.0,
                                   max_value=100.0, value=10.0, step=1.0,
                                   key="wx_rain")
        wres = check_weather(temp_c, humidity, wind, rain)
        weather_ok = wres["decision"].startswith("GO")
        weather_verdict = ("OK to spray (check the label)" if weather_ok
                           else "WAIT")
        if weather_ok:
            st.success(f"**{weather_verdict}**")
        else:
            st.error(f"**{weather_verdict}**")
        for rule in wres["why"]:
            if rule.get("url"):
                st.write(f"- {rule['text']}  "
                         f"Source: [{rule['source']}]({rule['url']})")
            else:
                st.write(f"- {rule['text']}  Source: {rule['source']}")
        for note in wres.get("notes", []):
            st.info(note)
        st.caption("The product label always overrides these rules.")

    if field_bytes is None:
        st.info("Pick a demo or upload a field photo to see the plan.")
    else:
        try:
            field_img = _decode(field_bytes)
        except Exception:
            st.error("Could not read this field photo. Please try another.")
            st.stop()

        field_key = hashlib.md5(
            source.encode() + field_bytes).hexdigest()

        if st.session_state.get("field_key") != field_key:
            with st.spinner("Checking each square..."):
                try:
                    cells = _analyze_grid(field_img)
                except Exception as exc:
                    st.error(f"Could not analyse this field photo: {exc}")
                    st.stop()
            st.session_state["field_key"] = field_key
            st.session_state["field_cells"] = cells
        else:
            cells = st.session_state["field_cells"]

        grid = _grid_from_cells(cells)
        result = field_sim.compare(
            grid, sec_move=int(sec_move), sec_spray=int(sec_spray),
            litres_per_cell=float(litres_per_square))

        counts = pd.Series([c["action"] for c in cells]).value_counts()
        sprayed = int(counts.get("Spray", 0))
        checked = int(counts.get("Check closer", 0))
        skipped = int(counts.get("Skip", 0))
        no_plant = int(counts.get("No plant found", 0))

        if not weather_ok:
            banner_action = "Check closer"
            headline = "WAIT - do not spray now"
            rule_text = (wres["why"][0]["text"] if wres.get("why")
                         else "Weather conditions are not suitable for spraying.")
            plan = []
            if sprayed:
                plan.append(f"{sprayed} of 9 squares to spray")
            if checked:
                plan.append(f"{checked} "
                            f"{'square needs' if checked == 1 else 'squares need'} "
                            f"a closer look")
            if not plan:
                plan.append("no spraying needed")
            reason = (f"{rule_text} When conditions improve: "
                      f"{' and '.join(plan)}.")
        elif sprayed:
            banner_action = "Spray"
            headline = f"Spray {sprayed} of 9 squares"
            parts = []
            if checked:
                parts.append(f"{checked} "
                             f"{'needs' if checked == 1 else 'need'} a closer look")
            if skipped:
                parts.append(f"{skipped} skipped")
            if no_plant:
                parts.append(f"{no_plant} no plant")
            reason = (", ".join(parts) + f". Weather: {weather_verdict}.")
        elif checked:
            banner_action = "Check closer"
            headline = (f"{checked} square needs a closer look" if checked == 1
                        else f"{checked} squares need a closer look")
            reason = (f"No square reached the spray threshold yet. "
                      f"Weather: {weather_verdict}.")
        else:
            banner_action = "Skip"
            headline = "No spraying needed"
            reason = (f"No plant found in any square." if no_plant == 9 else
                      f"All plant squares are below the skip threshold. "
                      f"Weather: {weather_verdict}.")
        _banner(banner_action, headline, reason)

        notice = st.session_state.pop("field_notice", None)
        if notice:
            st.success(notice)

        st.image(cv2.cvtColor(_draw_field(field_img, cells),
                              cv2.COLOR_BGR2RGB), width="stretch")
        st.caption("Colours: red = Spray, green = Skip, amber = Check closer, "
                   "grey = No plant. * = confirmed by close-up. "
                   "Disease names are not shown on the map.")

        with st.expander("Square details"):
            st.dataframe(_cells_table(cells), width="stretch",
                         hide_index=True)

        with st.expander("Explain one square (Grad-CAM + RAG advice)"):
            st.caption("Grad-CAM shows which part of the crop drove the "
                       "model's guess. RAG advice comes only from the "
                       "source-linked guide sections in docs/.")
            names = [c["name"] for c in cells]
            default_idx = next(
                (i for i, c in enumerate(cells)
                 if c["action"] == "Spray"
                 and rag.advice_for(c.get("class_name"))), 0)
            pick = st.selectbox("Square to explain", names,
                                index=default_idx,
                                key=f"explain_square_{field_key}")
            explain_cell = next(c for c in cells if c["name"] == pick)
            explain_img = explain_cell.get("explain_img")
            if explain_img is None:
                x0, y0, x1, y1 = explain_cell["bbox"]
                explain_img = field_img[y0:y1, x0:x1]
            ec1, ec2 = st.columns(2)
            with ec1:
                st.image(cv2.cvtColor(explain_img, cv2.COLOR_BGR2RGB),
                         caption=f"{pick} - image used",
                         width="stretch")
            with ec2:
                if explain_cell["action"] == "No plant found":
                    st.info("The plant gate stopped this square, so Grad-CAM "
                            "is not shown.")
                else:
                    try:
                        _, gcam = predict.gradcam(
                            model, explain_img,
                            explain_cell.get("class_index"))
                        st.image(cv2.cvtColor(gcam, cv2.COLOR_BGR2RGB),
                                 caption="Grad-CAM: where the AI looked",
                                 width="stretch")
                    except Exception:
                        st.info("Grad-CAM could not be drawn for this square.")
            conf = explain_cell.get("confidence")
            conf_text = f"{conf * 100:.0f}%" if conf is not None else "-"
            st.write(f"**{pick}: {explain_cell['action']}** · "
                     f"{explain_cell.get('display_class') or 'no plant'} · "
                     f"confidence {conf_text}")
            if (explain_cell["action"] == "Spray"
                    and explain_cell.get("class_name")
                    and "healthy" not in str(
                        explain_cell["class_name"]).lower()):
                _advice_card(explain_cell["class_name"])
            elif explain_cell["action"] == "Check closer":
                st.info("No pesticide advice until a close-up confirms the "
                        "problem.")
            elif explain_cell["action"] == "Skip":
                st.success("No disease detected in this square; no spray "
                           "advice needed.")
            else:
                st.info("No plant found in this square, so there is no "
                        "disease advice.")

        check_cells = [c for c in cells if c["action"] == "Check closer"]
        if check_cells:
            st.subheader("Close-up check")
            st.caption("A wide photo is for scouting. Confirm uncertain "
                       "squares with one close-up leaf photo.")
            for cell in check_cells:
                with st.expander(f"Take a closer look at {cell['name']}"):
                    st.write(cell["reason"])
                    up_close = st.file_uploader(
                        f"Upload a close-up for {cell['name']}",
                        type=["jpg", "jpeg", "png"],
                        key=f"cu_upload_{field_key}_{cell['name']}")
                    if up_close is not None:
                        if st.button(f"Use this close-up for {cell['name']}",
                                     key=f"cu_use_up_{field_key}_{cell['name']}"):
                            try:
                                close_img = _decode(up_close.getvalue())
                                close_r = _single_result(close_img)
                                _apply_closeup(cell, close_r, "uploaded close-up",
                                               close_img)
                                st.session_state["field_cells"] = cells
                                st.session_state["field_notice"] = (
                                    f"{cell['name']} updated from close-up: "
                                    f"{close_r['action']}.")
                                st.rerun()
                            except Exception:
                                st.error("Could not read that close-up. "
                                         "Please try another.")
                    if st.button("Use demo close-up",
                                 key=f"cu_demo_{field_key}_{cell['name']}"):
                        files = _closeup_files()
                        if not files:
                            st.warning("No demo close-ups found. "
                                       "Run make_demo_set.py.")
                        else:
                            idx = st.session_state.get("demo_closeup_idx", 0)
                            path = files[idx % len(files)]
                            st.session_state["demo_closeup_idx"] = idx + 1
                            close_img = cv2.imread(str(path))
                            close_r = _single_result(close_img)
                            _apply_closeup(cell, close_r, path.name, close_img)
                            st.session_state["field_cells"] = cells
                            st.session_state["field_notice"] = (
                                f"{cell['name']} updated from close-up: "
                                f"{close_r['action']}.")
                            st.rerun()
        else:
            st.success("No squares need a closer look.")

        st.subheader("Regular vs our targeted plan")
        a = result["A"]
        b = result["B"]
        a_min = a["seconds"] / 60.0
        b_min = b["seconds"] / 60.0
        diff_l = round(a["litres"] - b["litres"], 2)
        diff_pct = (round(100 * diff_l / a["litres"], 1)
                    if a["litres"] else 0.0)
        diff_min = (a["seconds"] - b["seconds"]) / 60.0
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("**Regular spraying (Mode A)**")
            st.write(f"9 squares · {a['litres']:.2f} L · {a_min:.1f} min")
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("**Our targeted spraying (Mode B)**")
            st.write(f"{sprayed} squares sprayed · {b['litres']:.2f} L · "
                     f"{b_min:.1f} min")
            st.markdown("</div>", unsafe_allow_html=True)
        st.markdown(f"**Difference:** {diff_l:.2f} litres less "
                    f"({diff_pct:.1f}%), {diff_min:.1f} minutes less.")
        if price is not None:
            st.write(f"Money saved: {diff_l * price:.2f} "
                     f"(at {price:.2f} per litre).")

        if checked:
            worst_l = b["litres"] + checked * float(litres_per_square)
            worst_min = (b["seconds"] + checked * int(sec_spray)) / 60.0
            pending_text = (f"Pending: {checked} square needs a closer look."
                            if checked == 1 else
                            f"Pending: {checked} squares need a closer look.")
            st.info(f"{pending_text} "
                    f"Best case (all healthy): {b['litres']:.2f} L, "
                    f"{b_min:.1f} min. Worst case (all need spraying): "
                    f"{worst_l:.2f} L, {worst_min:.1f} min.")
        else:
            worst_l, worst_min = None, None

        labels = ["A: spray all", "B: targeted"]
        litres = [a["litres"], b["litres"]]
        minutes = [a_min, b_min]
        if checked:
            labels.append("B: all pending spray")
            litres.append(worst_l)
            minutes.append(worst_min)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].bar(labels, litres, color=["#B71C1C", "#2E7D32", "#A5D6A7"][:len(labels)])
        axes[0].set_title("Litres")
        axes[0].tick_params(axis="x", labelsize=8)
        axes[1].bar(labels, minutes, color=["#B71C1C", "#2E7D32", "#A5D6A7"][:len(labels)])
        axes[1].set_title("Minutes")
        axes[1].tick_params(axis="x", labelsize=8)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Route comparison")
        route_labels = {}
        for c in cells:
            txt = c["action"]
            if c["action"] == "Spray" and c.get("priority"):
                txt += f"\n{c['priority']}"
            route_labels[(c["row"], c["col"])] = txt
        fig_a = field_sim.draw(
            grid, a, f"Mode A: spray all - {a['litres']:.2f} L, "
                     f"{a_min:.1f} min", labels=route_labels)
        fig_b = field_sim.draw(
            grid, b, f"Mode B: targeted - {b['litres']:.2f} L, "
                     f"{b_min:.1f} min", labels=route_labels)
        rc1, rc2 = st.columns(2)
        rc1.pyplot(fig_a)
        rc2.pyplot(fig_b)
        plt.close(fig_a)
        plt.close(fig_b)
        st.caption("Solid blue arrows = nozzle ON. Dashed grey arrows = "
                   "nozzle OFF.")

        st.subheader("Route steps")
        steps = []
        for i, (r, c) in enumerate(b["route"]):
            cell = next(x for x in cells
                        if x["row"] == r and x["col"] == c)
            on = b["nozzle_on"][i]
            suffix = f" ({cell['action']}"
            if on and cell.get("priority"):
                suffix += f" - {cell['priority']}"
            suffix += ")"
            steps.append(f"{i + 1}. {cell['name']} - nozzle "
                         f"{'ON' if on else 'OFF'}{suffix}")
        for step in steps:
            st.write(step)

        plan_rows = []
        for i, (r, c) in enumerate(b["route"]):
            cell = next(x for x in cells
                        if x["row"] == r and x["col"] == c)
            plan_rows.append({
                "square": cell["name"],
                "decision": cell["action"],
                "priority": cell.get("priority") or "",
                "disease": _clean(cell.get("class_name")),
                "confidence": cell.get("confidence"),
                "severity %": cell.get("severity_pct"),
                "litres": (float(litres_per_square)
                           if cell["action"] == "Spray" else 0.0),
                "route_order": i + 1,
                "nozzle": "ON" if b["nozzle_on"][i] else "OFF",
                "confirmed_by_closeup": bool(cell.get("confirmed_by_closeup")),
                "reason": cell["reason"],
            })
        plan_df = pd.DataFrame(plan_rows)
        st.download_button(
            "Download spray_plan.csv",
            plan_df.to_csv(index=False).encode(),
            "spray_plan.csv", "text/csv",
        )

        with st.expander("Answer key (presenter only)"):
            if source.startswith("Demo 1") and MANIFEST.exists():
                key = pd.read_csv(MANIFEST)
                model_rows = pd.DataFrame([{
                    "square": c["name"],
                    "model decision": c["action"],
                    "model priority": c.get("priority") or "",
                } for c in cells])
                key = key.merge(model_rows, on="square", how="left")
                key["match"] = np.where(
                    key["decision"] == key["model decision"], "yes", "no")
                key["true class"] = key["true class"].map(_clean)
                st.dataframe(key, width="stretch", hide_index=True)
                st.caption("True classes come from the held-out validation "
                           "folder. The model decisions are the live pipeline "
                           "results, not hard-coded labels.")
            else:
                st.info("The answer key is only for Demo 1.")
