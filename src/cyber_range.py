"""
cyber_range.py - visuals and helpers for the live attack-simulator page.

Nothing here attacks anything. It replays *recorded* CIC-IDS2017 attack flows
(real, pre-captured, labelled connections) past the already-trained detectors,
and draws a security-operations-centre view of what the AI sees in real time.
"""
import html

import numpy as np

# One make-believe source address and colour per attack family, so the map and
# the alert feed can tell the attackers apart. These are display labels only.
ATTACKERS = {
    "DoS":        {"ip": "172.16.0.11", "name": "DoS flood",       "angle": 205, "color": "#eb6834"},
    "DDoS":       {"ip": "203.0.113.7", "name": "DDoS botnet",     "angle": 240, "color": "#d6402a"},
    "PortScan":   {"ip": "198.51.100.3", "name": "Port scanner",   "angle": 300, "color": "#1baf7a"},
    "BruteForce": {"ip": "192.0.2.44",  "name": "Brute force",     "angle": 150, "color": "#eda100"},
    "WebAttack":  {"ip": "203.0.113.91", "name": "Web attack",     "angle": 110, "color": "#e87ba4"},
    "Bot":        {"ip": "172.16.0.99", "name": "Botnet C2",       "angle": 335, "color": "#6250d6"},
}
SERVER = {"ip": "10.0.0.5", "name": "Company web server"}


def attacker_pos(angle, r=150, cx=250, cy=210):
    a = np.radians(angle)
    return cx + r * np.cos(a), cy + r * np.sin(a)


def network_map_svg(active, blocked, detected_now, benign_rate):
    """Return an SVG string of the live network map.
    active: set of families currently attacking
    blocked: set of families the agent has blocked (traffic stopped)
    detected_now: set of families with a fresh detection this tick (flash)
    """
    cx, cy = 250, 210
    parts = [f"<svg viewBox='0 0 500 420' xmlns='http://www.w3.org/2000/svg' "
             f"style='width:100%;max-width:620px;font-family:ui-sans-serif,system-ui'>"]
    parts.append("<rect x='0' y='0' width='500' height='420' rx='14' fill='#0b1020'/>")
    # subtle concentric rings
    for rr in (70, 110, 150):
        parts.append(f"<circle cx='{cx}' cy='{cy}' r='{rr}' fill='none' stroke='#1b2440' stroke-width='1'/>")
    # links from each attacker to the server
    for fam, a in ATTACKERS.items():
        ax, ay = attacker_pos(a["angle"])
        if fam in blocked:
            color, w, dash, op = "#2b3350", 2, "2 6", 0.5
        elif fam in active:
            color, w, dash, op = a["color"], (4 if fam in detected_now else 3), "6 5", 1.0
        else:
            continue
        parts.append(f"<line x1='{ax:.0f}' y1='{ay:.0f}' x2='{cx}' y2='{cy}' stroke='{color}' "
                     f"stroke-width='{w}' stroke-dasharray='{dash}' opacity='{op}'>")
        if fam in active and fam not in blocked:
            parts.append(f"<animate attributeName='stroke-dashoffset' from='22' to='0' dur='0.6s' "
                         f"repeatCount='indefinite'/>")
        parts.append("</line>")
    # benign traffic links (always a few, calm blue)
    for ang in (20, 55, 85):
        bx, by = attacker_pos(ang, r=150)
        parts.append(f"<line x1='{bx:.0f}' y1='{by:.0f}' x2='{cx}' y2='{cy}' stroke='#2a78d6' "
                     f"stroke-width='1.5' opacity='0.5'/>")
        parts.append(f"<circle cx='{bx:.0f}' cy='{by:.0f}' r='5' fill='#2a78d6' opacity='0.7'/>")
    # server
    under_attack = bool(active - blocked)
    ring = "#d6402a" if under_attack else "#1baf7a"
    parts.append(f"<circle cx='{cx}' cy='{cy}' r='34' fill='#111a30' stroke='{ring}' stroke-width='3'/>")
    if under_attack:
        parts.append(f"<circle cx='{cx}' cy='{cy}' r='34' fill='none' stroke='{ring}' stroke-width='3'>"
                     f"<animate attributeName='r' from='34' to='52' dur='1s' repeatCount='indefinite'/>"
                     f"<animate attributeName='opacity' from='0.8' to='0' dur='1s' repeatCount='indefinite'/></circle>")
    parts.append(f"<text x='{cx}' y='{cy-2}' fill='#e8ecf5' font-size='13' font-weight='700' "
                 f"text-anchor='middle'>SERVER</text>")
    parts.append(f"<text x='{cx}' y='{cy+14}' fill='#8b93a7' font-size='10' text-anchor='middle'>{SERVER['ip']}</text>")
    # benign label
    bx, by = attacker_pos(55, r=150)
    parts.append(f"<text x='{bx:.0f}' y='{by-12:.0f}' fill='#2a78d6' font-size='10' text-anchor='middle'>normal users</text>")
    # attacker nodes
    for fam, a in ATTACKERS.items():
        ax, ay = attacker_pos(a["angle"])
        if fam in blocked:
            fill, stroke = "#1a2136", "#2b3350"
        elif fam in active:
            fill, stroke = a["color"], a["color"]
        else:
            fill, stroke = "#141b2e", "#232c46"
        parts.append(f"<circle cx='{ax:.0f}' cy='{ay:.0f}' r='22' fill='{fill}' stroke='{stroke}' stroke-width='2'/>")
        if fam in blocked:
            # shield / blocked mark
            parts.append(f"<text x='{ax:.0f}' y='{ay+5:.0f}' font-size='18' text-anchor='middle'>🛡</text>")
        name_fill = "#fff" if (fam in active and fam not in blocked) else "#6b7390"
        parts.append(f"<text x='{ax:.0f}' y='{ay+4:.0f}' fill='{name_fill}' "
                     f"font-size='9' font-weight='700' text-anchor='middle'>{html.escape(fam)}</text>")
        lab = "BLOCKED" if fam in blocked else (a["ip"] if fam in active else "idle")
        parts.append(f"<text x='{ax:.0f}' y='{ay+34:.0f}' fill='#8b93a7' font-size='9' text-anchor='middle'>{lab}</text>")
    parts.append("</svg>")
    return "".join(parts)


def gauge_svg(value, label, color="#2a78d6", vmax=100, suffix="%"):
    """A simple horizontal bar 'gauge' for a KPI."""
    frac = max(0.0, min(1.0, value / vmax))
    return (f"<div style='font-family:ui-sans-serif,system-ui;margin-bottom:6px'>"
            f"<div style='display:flex;justify-content:space-between;font-size:12px;color:#8b93a7'>"
            f"<span>{label}</span><span style='color:#e8ecf5;font-weight:700'>{value:.0f}{suffix}</span></div>"
            f"<div style='background:#1b2440;border-radius:6px;height:10px;overflow:hidden'>"
            f"<div style='width:{frac*100:.0f}%;height:10px;background:{color}'></div></div></div>")


def alert_row(t, fam, ip, action, ok):
    icon = "🚫" if action == "BLOCK" else ("⛔" if action == "ALERT" else "✅")
    color = "#d6402a" if action in ("ALERT", "BLOCK") else "#1baf7a"
    return (f"<div style='font-family:ui-monospace,monospace;font-size:12px;padding:3px 8px;"
            f"border-left:3px solid {color};background:#0e1424;margin-bottom:3px;color:#cdd3e0'>"
            f"<span style='color:#6b7390'>{t}</span> &nbsp;{icon} <b style='color:{color}'>{action}</b> "
            f"&nbsp;{html.escape(fam)} from {ip}</div>")
