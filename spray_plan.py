"""Build a spray plan from field-map cells and a field_sim result."""
from weather_rules import check_weather


def _priority(level):
    if level == "Severe":
        return "Urgent"
    if level == "Moderate":
        return "Soon"
    if level == "Mild":
        return "Monitor"
    return None


def _action(cell):
    action = cell.get("display_status")
    if action:
        # Clarity is never a separate outcome; a soft photo is just a closer look.
        return "Check closer" if action == "Retake" else action
    # Backwards-compatible mapping for old callers.
    status = cell.get("status")
    if status == "infected":
        return "Spray"
    if status == "retake":
        return "Check closer"
    return "Skip"


def build_plan(cells, result, price_per_litre=None, weather=None,
               litres_per_cell=0.5):
    route = result["B"]["route"]
    nozzle = result["B"]["nozzle_on"]

    route_order = {}
    nozzle_map = {}
    for i, (r, c) in enumerate(route):
        for cell in cells:
            if cell["row"] == r and cell["col"] == c:
                route_order[cell["name"]] = i + 1
                nozzle_map[cell["name"]] = bool(nozzle[i])
                break

    per_square = []
    for cell in cells:
        name = cell["name"]
        action = _action(cell)
        if action == "No plant found":
            action = "No plant"
        level = cell.get("level")
        per_square.append({
            "cell": name,
            "action": action,
            "reason": cell.get("reason", ""),
            "priority": _priority(level) if action == "Spray" else "-",
            "route_order": route_order.get(name),
            "nozzle": "ON" if nozzle_map.get(name) else "OFF",
            "litres": (round(litres_per_cell, 2) if action == "Spray" else 0.0),
            "disease": cell.get("class"),
            "confidence": cell.get("confidence"),
            "severity": cell.get("severity"),
            "severity_text": cell.get("severity_text"),
        })

    counts = {k: 0 for k in ("Spray", "Check closer", "Skip", "No plant")}
    for p in per_square:
        counts[p["action"]] = counts.get(p["action"], 0) + 1

    total = len(per_square)
    sprayed = counts["Spray"]
    pct_sprayed = round(100.0 * sprayed / total, 1) if total else 0.0

    litres_a = result["A"]["litres"]
    litres_b = result["B"]["litres"]
    litres_saved = round(litres_a - litres_b, 2)
    time_saved = result["A"]["seconds"] - result["B"]["seconds"]
    money_saved = None
    if price_per_litre is not None:
        money_saved = round(litres_saved * price_per_litre, 2)

    steps = []
    for i, (r, c) in enumerate(route):
        name = None
        for cell in cells:
            if cell["row"] == r and cell["col"] == c:
                name = cell["name"]
                break
        if name is None:
            continue
        prio = None
        for p in per_square:
            if p["cell"] == name:
                prio = p["priority"]
                break
        on = nozzle[i]
        step = f"{i+1}. Go to {name} - nozzle {'ON' if on else 'OFF'}"
        if on and prio and prio != "-":
            step += f" ({prio})"
        steps.append(step)

    # One banner per field result. Spray wins if any square needs it.
    if sprayed > 0:
        banner = "Spray"
        headline = f"Spray {sprayed} of {total} sections"
        banner_reason = (f"{sprayed} square(s) reached the spray threshold; "
                         f"{counts['Skip']} skipped, "
                         f"{counts['Check closer']} need a closer look.")
    elif counts["Check closer"] > 0:
        banner = "Check closer"
        headline = f"Check closer: {counts['Check closer']} of {total} sections"
        banner_reason = ("No square reached the spray threshold, but some "
                         "close-ups need a closer look.")
    elif counts["No plant"] == total:
        banner = "No plant found"
        headline = "No plant found"
        banner_reason = ("No square had enough green leaf pixels; soil, sand "
                         "and background are not treated as disease.")
    else:
        banner = "Skip"
        headline = "No spraying needed"
        banner_reason = (f"All {counts['Skip']} plant squares are below the "
                         f"skip threshold.")

    if weather is not None:
        t = weather.get("temp_c", 28.0)
        h = weather.get("humidity_pct", 55.0)
        wn = weather.get("wind_kmh", 8.0)
        rn = weather.get("rain_pct", 10.0)
        wres = check_weather(t, h, wn, rn)
        if wres["decision"] == "WAIT":
            gate = "WAIT"
        else:
            gate = "OK to spray (check the label)"
        gate_reasons = [r["text"] for r in wres["why"]] + wres.get("notes", [])
    else:
        gate = "No weather data"
        gate_reasons = []

    totals = {
        "squares_sprayed": sprayed,
        "pct_field_sprayed": pct_sprayed,
        "litres_mode_a": litres_a,
        "litres_mode_b": litres_b,
        "litres_saved": litres_saved,
        "time_saved_seconds": time_saved,
        "time_saved_pct": result.get("time_saved_pct"),
        "money_saved": money_saved,
    }

    return {
        "per_square": per_square,
        "totals": totals,
        "steps": steps,
        "headline": headline,
        "banner": banner,
        "banner_reason": banner_reason,
        "counts": counts,
        "gate": gate,
        "gate_reasons": gate_reasons,
    }
