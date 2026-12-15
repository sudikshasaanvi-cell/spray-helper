import cv2
import numpy as np
import pandas as pd
import streamlit as st
import io

st.set_page_config(page_title="Smart Spray Planner", page_icon="🌿", layout="wide")

st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
html, body, [class*="css"] { font-size: 18px; }
.stButton>button { font-size: 20px; padding: 12px 24px; border-radius: 12px; }
.card { background: #F1F8E9; border-radius: 16px; padding: 20px; margin: 10px 0; }
.banner { border-radius: 16px; padding: 24px; font-size: 26px; font-weight: 700; text-align: center; margin: 10px 0; }
.banner-green { background: #C8E6C9; color: #1B5E20; }
.banner-red { background: #FFCDD2; color: #B71C1C; }
.banner-yellow { background: #FFF9C4; color: #F57F17; }
.banner-blue { background: #E3F2FD; color: #0D47A1; }
.metric-card { background: #FFFFFF; border: 2px solid #2E7D32; border-radius: 14px; padding: 16px; text-align: center; }
</style>
""", unsafe_allow_html=True)

import field_sim
from weather_rules import check_weather
import predict
import pipeline
import rag
import field_map
import field_pipeline
import spray_plan
import config

st.markdown("<h1 style='font-size:42px;'>🌿 Smart Spray Planner</h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size:22px; color:#2E7D32;'><b>Spray only where it is needed.</b></p>", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    # Advice is read directly from the matching guide section, so startup does
    # not need the Qdrant index or the embedding models.
    m, names = predict.load()
    return m, names


model, class_names = load_model()

tabPlan, tabSim, tabWeather, tabDetails, tabRes = st.tabs(
    ["Spray plan", "Simulation", "Weather", "Plant details", "📊 Results"])


def _clean(name):
    if not name:
        return ""
    return name.split("___")[-1].replace("_", " ").strip()


# ---------- Spray plan ----------
BANNER_CSS = {
    "Spray": "banner-red",
    "Check closer": "banner-yellow",
    "Retake": "banner-yellow",
    "No plant found": "banner-blue",
    "Skip": "banner-green",
}


def _decode_bytes(data):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("bad image")
    return img


def _upload_bytes(uploaded):
    """Read an UploadedFile without depending on its current file pointer."""
    if hasattr(uploaded, "getvalue"):
        return uploaded.getvalue()
    return uploaded.read()


def _show_banner(action, headline, reason):
    css = BANNER_CSS.get(action, "banner-blue")
    st.markdown(f"<div class='banner {css}'>{headline}</div>",
                unsafe_allow_html=True)
    st.markdown(f"**Why:** {reason}")


def _render_field_result(img, cells, grid, result, plan, overlay, info=None):
    """One banner + plan for a field photo or a 3x3 close-up sheet."""
    _show_banner(plan["banner"], plan["headline"], plan["banner_reason"])
    if info is not None:
        if info.get("yolo_used"):
            st.caption(f"Detector: {info['message']}")
        else:
            st.info(info.get("message", "Tile method used."))
    st.markdown(f"**Weather gate:** {plan['gate']}")
    if plan["gate_reasons"]:
        for reason in plan["gate_reasons"]:
            st.write(f"- {reason}")

    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), width="stretch")

    tot = plan["totals"]
    m1, m2, m3 = st.columns(3)
    with m1:
        saved = 0
        if tot["litres_mode_a"]:
            saved = round(100 * (tot["litres_mode_a"] - tot["litres_mode_b"])
                          / tot["litres_mode_a"], 1)
        st.markdown(f"<div class='metric-card'><b>Pesticide saved</b><br>"
                    f"<span style='font-size:32px;color:#2E7D32;'>{saved}%</span></div>",
                    unsafe_allow_html=True)
    with m2:
        st.markdown(f"<div class='metric-card'><b>Litres (A vs B)</b><br>"
                    f"<span style='font-size:22px;'>{tot['litres_mode_a']} → "
                    f"{tot['litres_mode_b']}</span></div>", unsafe_allow_html=True)
    with m3:
        st.markdown(f"<div class='metric-card'><b>Time saved</b><br>"
                    f"<span style='font-size:32px;color:#2E7D32;'>"
                    f"{tot['time_saved_pct']}%</span></div>",
                    unsafe_allow_html=True)
    if tot["money_saved"] is not None:
        st.write(f"Money saved: {tot['money_saved']}")

    st.subheader("Route steps")
    for step in plan["steps"]:
        st.write(step)
    st.caption("Use the dose on your label.")

    st.subheader("Spray amount per section")
    amt_df = pd.DataFrame(plan["per_square"])[
        ["cell", "action", "reason", "litres"]]
    st.dataframe(amt_df, use_container_width=True)

    if any("n_boxes" in c for c in cells):
        with st.expander("YOLO per-square details"):
            yolo_rows = [{
                "cell": c["name"],
                "action": c["display_status"],
                "boxes": c.get("n_boxes"),
                "affected boxes": c.get("n_affected_boxes"),
                "healthy boxes": c.get("n_healthy_boxes"),
                "affected cover %": round(100 * c.get("affected_cov", 0), 1),
                "best affected conf": c.get("best_affected_conf"),
                "plant cover %": round(100 * c.get("veg_fraction", 0), 1),
                "severity %": c.get("severity"),
            } for c in cells]
            st.dataframe(pd.DataFrame(yolo_rows), use_container_width=True)
            st.caption("Affected boxes are red, healthy boxes are green on "
                       "the map above.")

    # The simulation tab reads these keys, so it is filled from this photo.
    if len(grid) == 3 and len(grid[0]) == 3:
        for r in range(3):
            for c in range(3):
                status, level = grid[r][c]
                if status == "infected":
                    level = level or "Moderate"
                    st.session_state[f"sim{r}{c}"] = f"infected-{level}"
                elif status == "retake":
                    st.session_state[f"sim{r}{c}"] = "check closer"
                else:
                    st.session_state[f"sim{r}{c}"] = "healthy"

    st.subheader("Simulation (auto-filled from this photo)")
    figA = field_sim.draw(
        grid, result["A"],
        f"Mode A: spray all - {result['A']['litres']} L, "
        f"{result['A']['seconds']} s")
    figB = field_sim.draw(
        grid, result["B"],
        f"Mode B: AI-targeted - {result['B']['litres']} L, "
        f"{result['B']['seconds']} s")
    ca, cb = st.columns(2)
    ca.pyplot(figA)
    cb.pyplot(figB)
    st.success(f"Pesticide saved: {result['litres_saved_pct']}%  |  "
               f"Time saved: {result['time_saved_pct']}%")

    df = pd.DataFrame(plan["per_square"])
    st.download_button("Download spray_plan.csv",
                       df.to_csv(index=False).encode(),
                       "spray_plan.csv", "text/csv")
    ok, buf = cv2.imencode(".png", overlay)
    if ok:
        st.download_button("Download map PNG", buf.tobytes(),
                           "spray_map.png", "image/png")


def _item_bytes(item):
    """Read bytes from an upload or from a demo file already loaded as bytes."""
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    return _upload_bytes(item)


def _nine_photo_plan(files, price, weather):
    """Build a 3x3 contact sheet and analyse each close-up with the pipeline."""
    tile = 320
    rows = cols = 3
    sheet = np.full((tile * rows, tile * cols, 3), 235, np.uint8)
    cells, grid = [], []
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        x0, y0 = c * tile, r * tile
        x1, y1 = x0 + tile, y0 + tile
        name = chr(ord("A") + r) + str(c + 1)

        if i < len(files):
            img = cv2.resize(_decode_bytes(_item_bytes(files[i])), (tile, tile))
            sheet[y0:y1, x0:x1] = img
            res = pipeline.analyze(img)
        else:
            cv2.rectangle(sheet, (x0, y0), (x1, y1), (205, 205, 205), -1)
            res = {
                "action": "No plant found",
                "reason": "No photo uploaded for this square.",
                "class_name": None, "display_class": "", "confidence": None,
                "affected_score": None, "severity": None,
                "severity_text": None, "show_levels": False,
                "plant_fraction": 0.0,
            }

        action = res["action"]
        sev = res.get("severity") or {}
        level = sev.get("level") if res.get("show_levels") else None
        if action == "Spray":
            grid.append(("infected", level))
            status = "infected"
        elif action in ("Check closer", "Retake"):
            grid.append(("retake", None))
            status = "retake"
        else:
            grid.append(("healthy", None))
            status = "healthy"

        cells.append({
            "name": name, "row": r, "col": c, "bbox": (x0, y0, x1, y1),
            "status": status, "display_status": action,
            "reason": res["reason"], "class": res.get("class_name"),
            "confidence": res.get("confidence"),
            "affected_score": res.get("affected_score"),
            "severity": sev.get("pct"), "level": level,
            "severity_text": res.get("severity_text"),
            "veg_fraction": res.get("plant_fraction", 0.0),
            "subcrops_used": 1, "f": 1.0 if action == "Spray" else 0.0,
            "blur_var": 0, "next_step": "",
            "spray_votes": 1 if action == "Spray" else 0,
            "check_votes": 1 if action == "Check closer" else 0,
            "skip_votes": 1 if action == "Skip" else 0,
        })

    result = field_sim.compare(grid)
    plan = spray_plan.build_plan(
        cells, result,
        price_per_litre=(price if price > 0 else None),
        weather=weather, litres_per_cell=0.5)
    overlay = field_map.draw_field_map(sheet, cells, rows, cols)
    return sheet, cells, grid, result, plan, overlay


with tabPlan:
    left, right = st.columns([0.4, 0.6])
    with left:
        mode = st.radio("Photo input",
                        ["One field photo", "Nine close-up photos"],
                        horizontal=True, key="sp_mode")
        img_bytes, files = None, None
        if mode == "One field photo":
            up = st.file_uploader("Upload a field photo",
                                  type=["jpg", "jpeg", "png"], key="sp")
            st.caption("Take a photo of the plants you plan to spray, about "
                       "arm's length away.")
            db1, db2 = st.columns(2)
            if db1.button("Try the demo field", key="sp_demo"):
                try:
                    with open("samples/demo_field.png", "rb") as fh:
                        st.session_state["sp_bytes"] = fh.read()
                    st.session_state["sp_demo_field"] = True
                except Exception:
                    st.warning("Could not load the demo field.")
            if db2.button("Try a real field photo", key="sp_example"):
                try:
                    with open("samples/field_example.jpg", "rb") as fh:
                        st.session_state["sp_bytes"] = fh.read()
                    st.session_state["sp_demo_field"] = False
                except Exception:
                    st.warning("Could not load example photo.")
            if up is not None:
                img_bytes = _upload_bytes(up)
                st.session_state["sp_demo_field"] = False
            else:
                img_bytes = st.session_state.get("sp_bytes")
            if st.session_state.get("sp_demo_field"):
                st.caption("Demo field: A1 severe, A2 healthy, A3 moderate, "
                           "B2 bare soil (no spray).")
        else:
            files = st.file_uploader(
                "Upload 9 close-up photos (A1 to C3)",
                type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                key="sp_nine")
            st.caption("One photo per square. Missing squares are marked "
                       "No plant found.")
            if st.button("Try the 9 close-up demo", key="sp_nine_demo_btn"):
                st.session_state["sp_nine_demo"] = True
            if files:
                st.session_state["sp_nine_demo"] = False

        with st.expander("Inputs (advanced)"):
            yolo_ready = field_pipeline.yolo_available()
            use_yolo = st.checkbox(
                "Use YOLO detector", value=yolo_ready,
                disabled=not yolo_ready, key="sp_yolo",
                help="Finds leaf boxes, then checks affected squares. "
                     "Falls back to the tile method if weights are missing.")
            if not yolo_ready:
                st.caption(field_pipeline.yolo_status()["message"])
            rows = st.slider("Grid rows", 1, 6, 3, key="sp_rows")
            cols = st.slider("Grid cols", 1, 6, 3, key="sp_cols")
            strictness = st.selectbox("Strictness",
                                      ["cautious", "balanced", "fewer"],
                                      index=1, key="sp_strict")
            buffer = st.checkbox("Spread buffer (spray neighbours of infected)",
                                 key="sp_buffer")
            price = st.number_input("Price per litre (optional)", value=0.0,
                                    min_value=0.0, key="sp_price")
            st.subheader("Weather")
            t = st.number_input("Temp (C)", value=28.0, key="sp_t")
            h = st.number_input("Humidity (%)", value=55.0, key="sp_h")
            w = st.number_input("Wind (km/h)", value=8.0, key="sp_w")
            rn = st.number_input("Rain (%)", value=10.0, key="sp_rn")

    weather = {"temp_c": t, "humidity_pct": h,
               "wind_kmh": w, "rain_pct": rn}

    with right:
        if mode == "One field photo" and img_bytes is not None:
            info = None
            with st.spinner("Checking your plants..."):
                try:
                    img = _decode_bytes(img_bytes)
                    if use_yolo:
                        grid, cells, _, info = field_pipeline.analyze_field_v2(
                            img, rows, cols, use_yolo=True,
                            strictness=strictness)
                    else:
                        grid, cells, _ = field_map.analyze_field(
                            img, rows, cols, strictness=strictness)
                    result = field_sim.compare(
                        grid, buffer=buffer, sec_move=10, sec_spray=15,
                        litres_per_cell=0.5)
                    plan = spray_plan.build_plan(
                        cells, result,
                        price_per_litre=(price if price > 0 else None),
                        weather=weather, litres_per_cell=0.5)
                    if info is not None and info.get("yolo_used"):
                        overlay = field_pipeline.draw_field_map_v2(
                            img, cells, rows, cols, info.get("boxes"))
                    else:
                        overlay = field_map.draw_field_map(
                            img, cells, rows, cols)
                except Exception:
                    st.error("Could not read this photo. Please try another.")
                    st.stop()
            _render_field_result(img, cells, grid, result, plan, overlay,
                                 info=info)
        elif mode == "Nine close-up photos" and files:
            with st.spinner("Checking the nine close-ups..."):
                try:
                    img, cells, grid, result, plan, overlay = _nine_photo_plan(
                        files[:9], price, weather)
                except Exception:
                    st.error("Could not read one of these photos. "
                             "Please try again.")
                    st.stop()
            _render_field_result(img, cells, grid, result, plan, overlay)
        else:
            st.info("Upload a photo or try the example to see results.")


# ---------- Simulation ----------
with tabSim:
    st.write("Set each of the 9 field sections:")
    opts = ["healthy", "infected-Mild", "infected-Moderate", "infected-Severe", "check closer"]
    grid = []
    for r_ in range(3):
        cols_, row = st.columns(3), []
        for c_ in range(3):
            v = cols_[c_].selectbox(f"Row {r_+1}, Col {c_+1}", opts, key=f"sim{r_}{c_}")
            if v.startswith("infected"):
                row.append(("infected", v.split("-")[1]))
            elif v == "check closer":
                row.append(("retake", None))
            else:
                row.append((v, None))
        grid.append(row)
    st.subheader("Assumptions (simulation only)")
    sm = st.slider("Seconds to move across one section", 5, 30, 10, key="sim_sm")
    ss = st.slider("Extra seconds to spray one section", 5, 30, 15, key="sim_ss")
    lp = st.slider("Litres per section (full dose)", 0.1, 2.0, 0.5, key="sim_lp")
    buf = st.checkbox("Spread buffer", key="sim_buf")
    out = field_sim.compare(grid, sec_move=sm, sec_spray=ss, litres_per_cell=lp, buffer=buf)
    choice = st.radio("Show route", ["Spray everything", "AI-targeted"], horizontal=True, key="sim_route")
    mk = "A" if choice == "Spray everything" else "B"
    fig = field_sim.draw(grid, out[mk], f"{'Mode A' if mk=='A' else 'Mode B'}: {out[mk]['litres']} L, {out[mk]['seconds']} s")
    st.pyplot(fig)
    st.success(f"Pesticide saved: {out['litres_saved_pct']}%  |  Time saved: {out['time_saved_pct']}%")
    if out["B"]["retake_cells"]:
        st.warning("Check closer for sections: "
                   f"{[(r+1, c+1) for r, c in out['B']['retake_cells']]}")
    if out.get("buffer_cells"):
        st.info(f"Buffer added: {out['buffer_cells']}")


# ---------- Weather ----------
with tabWeather:
    t = st.number_input("Temperature (C)", value=28.0)
    h = st.number_input("Humidity (%)", value=55.0)
    w = st.number_input("Wind speed (km/h)", value=8.0)
    rn = st.number_input("Rain chance (%)", value=10.0)
    res = check_weather(t, h, w, rn)
    st.header(res["decision"])
    for rule in res["why"]:
        st.write(f"- {rule['text']}  Source: [{rule['source']}]({rule['url']})")
    for n in res["notes"]:
        st.info(n)


# ---------- Plant details ----------
with tabDetails:
    up = st.file_uploader("Upload a tomato leaf photo",
                          type=["jpg", "jpeg", "png"], key="pd")
    if up:
        with st.spinner("Checking your plant..."):
            try:
                img = _decode_bytes(_upload_bytes(up))
                r = pipeline.analyze(img)
            except Exception:
                st.error("Could not read this photo. Please try another.")
                st.stop()

        _show_banner(r["action"], r["action"], r["reason"])

        if r["action"] != "No plant found":
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Top class", r["display_class"] or "-")
            with c2:
                st.metric("Confidence",
                          f"{r['confidence'] * 100:.0f}%"
                          if r["confidence"] is not None else "-")
            with c3:
                st.metric("Disease score",
                          f"{r['affected_score'] * 100:.1f}%"
                          if r["affected_score"] is not None else "-")

            sev = r.get("severity")
            if sev is not None:
                if sev["pct"] is not None:
                    level = sev["level"] if r.get("show_levels") else None
                    st.metric("Leaf area affected", f"{sev['pct']}%", level)
                st.image(cv2.cvtColor(sev["overlay"], cv2.COLOR_BGR2RGB),
                         caption="Severity overlay")
                st.caption(r["severity_text"])
            else:
                st.caption("Severity is measured only for Spray or Check closer.")

            if r["action"] in ("Spray", "Check closer") and r["class_name"]:
                _, ov = predict.gradcam(model, img, r["class_index"])
                st.image(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB),
                         caption="Grad-CAM (where the model looked)")

            if (r["action"] == "Spray" and r["class_name"]
                    and "healthy" not in r["class_name"].lower()):
                advice = rag.advice_for(r["class_name"])
                if advice is None:
                    st.info("Ask your agriculture officer.")
                else:
                    st.markdown("**From the crop guide**")
                    for ch in advice:
                        st.markdown(ch["text"].replace("\n", "  \n"))
                        st.markdown(f"Source: [{ch['source']}]({ch['source']})")
                    st.caption("Use the dose on your own product label.")
            elif r["action"] == "Check closer":
                st.info("No pesticide advice until the photo is clearer.")

        df = pd.DataFrame([{
            "cell": "A1",
            "action": r["action"],
            "disease": r["display_class"],
            "confidence": (round(float(r["confidence"]), 3)
                           if r["confidence"] is not None else None),
            "disease_score": (round(float(r["affected_score"]), 3)
                              if r["affected_score"] is not None else None),
            "severity %": (r["severity"]["pct"]
                          if r.get("severity") else None),
        }])
        st.dataframe(df, use_container_width=True)


# ---------- Results ----------
with tabRes:
    st.subheader("Confusion matrix (lab validation)")
    try:
        st.image("results/confusion_matrix.png", width='stretch')
    except Exception:
        st.info("confusion_matrix.png not found.")
    st.subheader("Lab vs field accuracy")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.bar(["Lab (val)", "Field (PlantDoc)"], [0.9115, 0.2231], color=["#2E7D32", "#B71C1C"])
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    st.pyplot(fig)
    st.caption("Field accuracy is much lower due to domain shift.")
    st.subheader("Confidence threshold table")
    try:
        st.image("results/binary_threshold_table.png", width='stretch')
    except Exception:
        st.info("binary_threshold_table.png not found.")
