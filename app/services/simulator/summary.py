"""Plain-language summary and confidence note, built from the engine's own numbers."""

from __future__ import annotations

from typing import Any

from .model import NEUTRAL_STATUSES, RaceModel, tyre_kind

COMPOUND_SHORT = {
    "HYPERSOFT": "hypersoft",
    "ULTRASOFT": "ultrasoft",
    "SUPERSOFT": "supersoft",
    "SOFT": "soft",
    "MEDIUM": "medium",
    "HARD": "hard",
    "SUPERHARD": "superhard",
    "INTERMEDIATE": "intermediate",
    "WET": "wet",
}


def _desc(stints: list[dict[str, Any]]) -> str:
    stops = len(stints) - 1
    comps = "-".join(COMPOUND_SHORT.get(s["compound"], s["compound"].lower()) for s in stints)
    if stops == 0:
        return f"no-stop race on {comps}"
    laps = [s["end_lap"] for s in stints[:-1]]
    lap_txt = "lap " + str(laps[0]) if len(laps) == 1 else "laps " + ", ".join(map(str, laps[:-1])) + f" and {laps[-1]}"
    word = "one-stop" if stops == 1 else ("two-stop" if stops == 2 else f"{stops}-stop")
    return f"{word} {comps}, pitting on {lap_txt}"


def _names(codes: list[str], names: dict[str, str]) -> str:
    items = [names.get(c, c) for c in codes]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _reaction_lines(reactions: list[dict[str, Any]], names: dict[str, str]) -> list[str]:
    lines = []
    for r in reactions:
        who, lap, was = names.get(r["driver"], r["driver"]), r["lap"], r["from_lap"]
        how = "pitting" if r["reason"] == "cover" else "stopping under the safety car too"
        instead = f" instead of {was}" if was is not None else ""
        lines.append(f"{who} answers by {how}, on lap {lap}{instead}.")
    return lines


def _drop_off_lines(model: RaceModel, laps: list[dict[str, Any]], name: str) -> list[str]:
    """One line per stint the edited car runs past its tyre's usual life, with what the drop-off costs."""
    stints: list[list[dict[str, Any]]] = []
    for r in laps:
        if r["drop_off"] <= 0:
            continue
        prev = stints[-1][-1] if stints else None
        if prev and prev["sim_compound"] == r["sim_compound"] and r["sim_tyre_age"] > prev["sim_tyre_age"]:
            stints[-1].append(r)
        else:
            stints.append([r])
    lines = []
    for rows in stints:
        cost = sum(r["drop_off"] for r in rows)
        if cost < 0.5:
            continue
        comp = rows[0]["sim_compound"]
        life = model.params.tyre_life.get(comp)
        short = COMPOUND_SHORT.get(comp, comp.lower())
        lines.append(
            f"{name}'s {short}s pass their usual life of {life} laps on lap {rows[0]['lap']}, "
            f"and the drop-off after that costs {cost:.1f} s."
        )
    return lines


def build_summary(model: RaceModel, result: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    code = result["driver"]
    name = result["driver_name"].split()[-1] if result["driver_name"] else code
    names = {d.code: d.name.split()[-1] for d in model.race.drivers}
    final = result["final"]
    rp, sp, dt = final["real_position"], final["sim_position"], final["time_delta"]

    if result["unchanged"]:
        summary = (
            f"This is the real race: {name} on a {_desc(result['real_stints'])} "
            f"finishes P{rp}. Change the strategy to see what happens."
        )
    else:
        faster = "quicker" if dt < 0 else "slower"
        if sp == rp:
            first = f"On a {_desc(result['sim_stints'])}, {name} still finishes P{sp}"
        else:
            first = f"On a {_desc(result['sim_stints'])}, {name} finishes P{sp} instead of P{rp}"
        first += f", {abs(dt):.1f} s {faster} over the race than the real {_desc(result['real_stints'])}."
        parts = [first]

        real_order = {r["code"]: r["real_position"] for r in result["classification"]}
        sim_order = {r["code"]: r["sim_position"] for r in result["classification"]}
        gained = [c for c in real_order if c != code and real_order[c] < rp and sim_order[c] > sp]
        lost = [c for c in real_order if c != code and real_order[c] > rp and sim_order[c] < sp]
        if gained:
            parts.append(f"That puts {name} ahead of {_names(gained, names)}.")
        if lost:
            parts.append(f"{_names(lost, names)} {'finish' if len(lost) > 1 else 'finishes'} ahead instead.")

        parts.extend(_reaction_lines(result["reactions"], names))

        eff = result["effects"]
        pit, sc = eff["pit_stops"], eff["safety_car"]
        # A stop under a safety car costs its pit loss, and the queue then gives most of it back: say it once, net.
        sc_stop = any(
            r["sim_pit"] == "in" and r["real_pit"] != "in" and r["status"] in NEUTRAL_STATUSES for r in result["laps"]
        )
        if sc_stop and pit > 0 > sc:
            net = pit + sc
            pit, sc = (net, 0.0) if net > 0 else (0.0, net)
        why = []
        if abs(eff["tyres"]) >= 0.5:
            why.append(f"the tyres {'gain' if eff['tyres'] < 0 else 'cost'} {abs(eff['tyres']):.1f} s")
        if sc_stop and pit < 0.5:
            why.append("stopping under the safety car costs next to nothing")
        elif sc_stop and pit != eff["pit_stops"]:
            why.append(f"the stops cost {pit:.1f} s, less than usual since one is under the safety car")
        elif abs(pit) >= 0.5:
            why.append(f"the stops {'cost' if pit > 0 else 'save'} {abs(pit):.1f} s")
        if why:
            parts.append("Over the race, " + " and ".join(why) + ".")
        parts.extend(_drop_off_lines(model, result["laps"], name))

        if result["held"]:
            by_driver: dict[str, list[dict[str, Any]]] = {}
            for h in result["held"]:
                by_driver.setdefault(h["driver"], []).append(h)
            worst = max(by_driver.items(), key=lambda kv: sum(h["loss"] for h in kv[1]))
            loss = sum(h["loss"] for h in worst[1])
            if loss >= 0.5:
                parts.append(
                    f"{name} gets stuck behind {names.get(worst[0], worst[0])} for "
                    f"{len(worst[1])} lap{'s' if len(worst[1]) != 1 else ''}, losing about {loss:.1f} s."
                )
        if result["passes"]:
            passed = list(dict.fromkeys(p["driver"] for p in result["passes"]))
            parts.append(f"{name} passes {_names(passed, names)} on track.")
        if result["defended"]:
            kept = list(dict.fromkeys(d["driver"] for d in result["defended"]))
            parts.append(f"{_names(kept, names)} can't find a way past {name}.")
        if abs(sc) >= 0.5:
            parts.append(
                f"The safety car {'takes back' if sc > 0 else 'gives back'} {abs(sc):.1f} s as the field closes up."
            )
        summary = " ".join(parts)

    return summary, _confidence(model, result)


def _confidence(model: RaceModel, result: dict[str, Any]) -> dict[str, Any]:
    q = model.quality
    p = model.params
    notes: list[str] = []
    mo = q.get("model_only", {})
    mae = p.clean_mae
    within = mo.get("within_one_share", 0.0)
    level = 2 if (mae < 0.4 and within >= 0.75) else (1 if mae < 0.7 else 0)

    notes.append(
        f"With no changes this is the real race, lap for lap. On its own, the tyre model "
        f"predicts clean laps to within {mae:.2f} s on average, and replaying the race from the "
        f"model alone puts {mo.get('within_one', 0)} of {mo.get('drivers', 0)} drivers within one "
        f"place of their real finish."
    )
    code = result["driver"]
    ran = set(p.driver_compounds.get(code, []))
    unrun = sorted({s["compound"] for s in result["sim_stints"]} - ran - set(p.estimated_compounds))
    if unrun and not result["unchanged"]:
        level -= 1
        comp = ", ".join(c.lower() for c in unrun)
        notes.append(
            f"{result['driver_name']} never ran the {comp} in this race, so its wear comes from the rest of the field."
        )
    estimated = sorted({s["compound"] for s in result["sim_stints"]} & set(p.estimated_compounds))
    if estimated and not result["unchanged"]:
        level -= 1
        comp = ", ".join(c.lower() for c in estimated)
        notes.append(
            f"Nobody ran the {comp} in this race, so its pace and wear are estimated from the compounds either side of it."
        )
    swapped = any(
        r["real_compound"] is not None and tyre_kind(r["real_compound"]) != tyre_kind(r["sim_compound"])
        for r in result["laps"]
    )
    if swapped:
        level -= 1
        notes.append(
            "Conditions changed during this race: the gap between slicks, intermediates and full wets on each lap comes from "
            "the cars that ran each, so it's only as good as how many did."
        )
    if not result["unchanged"] and result["rivals_react"]:
        notes.append(
            f"Up to 5 cars near {result['driver_name']} can move a stop to answer a new one, stopping under the same "
            "safety car or covering an undercut, when that wins back a place the change took from them. Everyone else "
            "keeps their real strategy, and every car races the cars around it with the same overtaking and dirty-air "
            "rules."
        )
    elif not result["unchanged"]:
        notes.append(
            "Rivals reacting is off, so everyone else keeps their real strategy. They race the cars around them with "
            "the same overtaking and dirty-air rules, but they don't change their strategy in response."
        )
    if result["held"] or result["defended"]:
        notes.append("Traffic is modelled simply: a pass needs a clear pace advantage, set per track.")
    if q.get("pit_loss_default"):
        level -= 1
        notes.append("Too few stops to measure the pit loss here, so a typical value is used.")
    official = result["final"].get("official_position")
    if official and official != result["final"]["real_position"]:
        notes.append(
            f"Officially {result['driver_name']} was classified P{official}; positions here are on the road, before penalties."
        )
    level = max(0, min(2, level))
    return {"level": ["low", "medium", "high"][level], "notes": notes}
