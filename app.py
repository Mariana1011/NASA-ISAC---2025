# app.py — Órbitas, flechas, Δθ y energía de impacto (TNT)
# Ejecuta: streamlit run app.py

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import requests

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Constantes y utilidades
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
TAU = 2.0 * np.pi
AU  = 1.0
YEAR_DAYS = 365.25
# μ del Sol en UA^3/día^2 para que la Tierra tenga 1 UA y 365.25 d
MU_SUN = (TAU / YEAR_DAYS) ** 2

KM_PER_AU = 149_597_870.7
SECONDS_PER_DAY = 86_400.0
J_PER_TON_TNT = 4.184e9  # 1 tonelada de TNT

def rot2d(x, y, angle):
    c, s = np.cos(angle), np.sin(angle)
    return c*x - s*y, s*x + c*y

def ellipse_points(a, e, omega, num=800):
    f = np.linspace(0, TAU, num)                 # anomalía verdadera
    r = a * (1 - e**2) / (1 + e*np.cos(f))
    x_pf, y_pf = r * np.cos(f), r * np.sin(f)
    return rot2d(x_pf, y_pf, omega)

def mean_motion(a):
    return np.sqrt(MU_SUN / a**3)                # rad/día

def kepler_E_from_M(M, e, tol=1e-10, itmax=50):
    M = np.mod(M, TAU)
    E = M if e < 0.8 else np.pi
    for _ in range(itmax):
        f  = E - e*np.sin(E) - M
        fp = 1 - e*np.cos(E)
        dE = -f/fp
        E += dE
        if abs(dE) < tol:
            break
    return E

def true_anomaly_from_M(M, e):
    E = kepler_E_from_M(M, e)
    b = np.sqrt((1+e)/(1-e))
    f = 2*np.arctan2(b*np.sin(E/2), np.cos(E/2))
    return (f + TAU) % TAU

def earth_true_longitude(day):
    return (TAU / YEAR_DAYS * day) % TAU

def rv_elliptic(a, e, f):
    r = a * (1 - e**2) / (1 + e*np.cos(f))
    h = np.sqrt(MU_SUN * a * (1 - e**2))
    x_pf = r * np.cos(f); y_pf = r * np.sin(f)
    vx_pf = - (MU_SUN / h) * np.sin(f)
    vy_pf =   (MU_SUN / h) * (e + np.cos(f))
    return x_pf, y_pf, vx_pf, vy_pf, r, h

def elements_from_rv(r_vec, v_vec):
    rx, ry = r_vec; vx, vy = v_vec
    r = np.hypot(rx, ry); v2 = vx*vx + vy*vy
    eps = 0.5*v2 - MU_SUN/r                   # energía específica
    a = - MU_SUN / (2*eps)
    h_z = rx*vy - ry*vx; h = abs(h_z)
    rv_dot = rx*vx + ry*vy
    ex = ((v2 - MU_SUN/r)*rx - rv_dot*vx) / MU_SUN
    ey = ((v2 - MU_SUN/r)*ry - rv_dot*vy) / MU_SUN
    e = np.hypot(ex, ey)
    b = a * np.sqrt(1 - e*e) if e < 1 else np.nan
    omega = np.arctan2(ey, ex)
    rpx, rpy = rot2d(rx, ry, -omega)
    f0 = np.arctan2(rpy, rpx) % TAU
    return a, e, b, omega, (ex, ey), h, eps, f0

def M_from_f(f, e):
    E = 2*np.arctan2(np.tan(f/2)*np.sqrt(1-e), np.sqrt(1+e))
    E = (E + TAU) % TAU
    return (E - e*np.sin(E)) % TAU

def rv_from_elements(a, e, omega, f):
    x_pf, y_pf, vx_pf, vy_pf, r, h = rv_elliptic(a, e, f)
    x, y   = rot2d(x_pf, y_pf, omega)
    vx, vy = rot2d(vx_pf, vy_pf, omega)
    return (x, y), (vx, vy), r, h

def add_arrow(fig, x, y, vx, vy, scale=0.05, name="v", show_head=True, color="white"):
    norm = np.hypot(vx, vy)
    if norm < 1e-12:
        return
    ux, uy = vx / norm, vy / norm
    L = float(scale)
    x2 = x + L * ux; y2 = y + L * uy
    fig.add_annotation(
        x=x2, y=y2, ax=x, ay=y,
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True, arrowsize=2.5, arrowwidth=2.2,
        arrowhead=3 if show_head else 0, arrowcolor=color, name=name
    )

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# CAD JPL (opcional, no afecta la simulación si falla)
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
CAD_URL = "https://ssd-api.jpl.nasa.gov/cad.api"
def fetch_cad(date_min="2000-01-01", date_max="2100-01-01", dist_max="0.05", limit=100):
    params = {
        "date-min": date_min, "date-max": date_max, "dist-max": dist_max,
        "sort": "dist", "limit": str(limit), "fullname": "true",
        "fields": "des,cd,dist,v_rel,fullname"
    }
    try:
        r = requests.get(CAD_URL, params=params, timeout=12)
        r.raise_for_status()
        js = r.json()
        fields = js.get("fields", []); data = js.get("data", [])
        return [dict(zip(fields, row)) for row in data], None
    except Exception as e:
        return [], str(e)

if 'cad_items' not in st.session_state:
    st.session_state['cad_items'] = []; st.session_state['cad_error'] = None
if 'cad_selected' not in st.session_state:
    st.session_state['cad_selected'] = None

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Impacto Tierra–Asteroide: Δθ, |v| y energía", layout="wide", page_icon="☄️")
st.title("☄️ Dirección (Δθ), magnitud |v| y energía de impacto (TNT)")

# Sidebar CAD
with st.sidebar:
    st.header("NEOs (JPL CAD)")
    date_min = st.text_input("Fecha mínima", "2000-01-01")
    date_max = st.text_input("Fecha máxima", "2100-01-01")
    dist_max = st.text_input("Distancia máx (UA)", "0.05")
    limit = st.number_input("Límite", min_value=10, max_value=300, value=100, step=10)
    if st.button("Buscar NEOs"):
        items, err = fetch_cad(date_min, date_max, dist_max, limit)
        st.session_state['cad_items'] = items; st.session_state['cad_error'] = err
        st.session_state['cad_selected'] = None
    cad_items = st.session_state['cad_items']; cad_error = st.session_state['cad_error']
    if cad_error:
        st.warning("CAD JPL no disponible (red/SSL). La simulación continúa sin CAD.")
    elif cad_items:
        labels = [f"{it.get('fullname') or it.get('des')} — {it.get('cd')} — dist={it.get('dist')} UA — v_rel={it.get('v_rel')} km/s" for it in cad_items]
        idx = st.selectbox("Selecciona un acercamiento", range(len(labels)), format_func=lambda i: labels[i])
        st.session_state['cad_selected'] = cad_items[idx]

# Controles principales (ángulo y magnitud de v en impacto)
c1, c2, c3, c4 = st.columns([1,1,1,1])
with c1:
    ang_deg = st.slider("Δθ: v_Tierra → v_Meteorito (°)", -170, 170, 0, 1,
                        help="0° = misma dirección tangencial que la Tierra; + = CCW.")
with c2:
    impact_day = st.slider("Día de impacto (orienta posición en t=0)", 0, 730, 120, 1)
with c3:
    # Rango típico de velocidades de entrada: entre 11–72 km/s; típico 17–25 km/s
    vM_kms = st.slider("|v_m| en t=0 (km/s)", 12.0, 72.0, 20.0, 0.5,
                       help="Magnitud de la velocidad del meteorito en el instante de impacto.")
with c4:
    days_before = st.slider("Días antes del impacto (t = -Δ)", 0, 300, 50, 1)

st.caption(
    "- **t = 0**: posición común (1 UA); ajustas **dirección Δθ** y **magnitud |v_m| (km/s)** del meteorito.\n"
    "- A partir de (r, v) en t=0 se recalculan **a, e, b, ω** y se propaga a t<0.\n"
)

# Parámetros físicos del meteorito (para energía)
c5, c6 = st.columns([1,1])
with c5:
    diam_m = st.slider("Diámetro meteorito (m)", 10.0, 5000.0, 100.0, 10.0)
with c6:
    rho = st.number_input("Densidad (kg/m³)", min_value=500.0, max_value=8000.0, value=3000.0, step=100.0)

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Estado en impacto y elementos orbitales
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Tierra en t=0
lambda_E_impact = earth_true_longitude(impact_day)
r0 = np.array([np.cos(lambda_E_impact)*AU, np.sin(lambda_E_impact)*AU])

vE_mag0_AUday = np.sqrt(MU_SUN / 1.0)          # ≈ 2π/365.25 AU/día
tangent_E0 = np.array([-np.sin(lambda_E_impact), np.cos(lambda_E_impact)])  # unitario tangencial
vE0 = vE_mag0_AUday * tangent_E0

# Meteorito en t=0: magnitud (km/s) → AU/día; dirección = tangente rotada Δθ
vM_mag0_AUday = (vM_kms * SECONDS_PER_DAY) / KM_PER_AU
ang_rad = np.deg2rad(ang_deg)
v_dir_x, v_dir_y = rot2d(tangent_E0[0], tangent_E0[1], ang_rad)
vM0 = vM_mag0_AUday * np.array([v_dir_x, v_dir_y])

# Elementos orbitales a partir de (r0, vM0)
a_ast, e_ast, b_ast, omega_ast, e_vec, h_ast, eps_ast, f0_ast = elements_from_rv(r0, vM0)

# Órbitas completas
xE_orb, yE_orb = ellipse_points(1.0, 0.0, 0.0)
if e_ast < 1.0:
    xA_orb, yA_orb = ellipse_points(a_ast, e_ast, omega_ast)
else:
    xA_orb, yA_orb = np.array([np.nan]), np.array([np.nan])

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Propagación a tiempo t = -Δ
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
Δ = float(days_before)

# Tierra a t=-Δ
f_E_now = (lambda_E_impact - (TAU / YEAR_DAYS) * Δ) % TAU
xE = np.cos(f_E_now) * AU; yE = np.sin(f_E_now) * AU
vxE = -vE_mag0_AUday * np.sin(f_E_now); vyE =  vE_mag0_AUday * np.cos(f_E_now)

# Meteorito a t=-Δ
if e_ast < 1.0:
    n_ast = mean_motion(a_ast)
    M0 = M_from_f(f0_ast, e_ast)
    M_now = (M0 - n_ast * Δ) % TAU
    fA_now = true_anomaly_from_M(M_now, e_ast)
    (xA, yA), (vxA, vyA), rA, hA = rv_from_elements(a_ast, e_ast, omega_ast, fA_now)
else:
    xA, yA = r0; vxA, vyA = vM0; fA_now = f0_ast
r_now = np.hypot(xA, yA)

# Distancia actual
dist = np.hypot(xA - xE, yA - yE)

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Ángulo entre flechas (velocidades actuales)
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
uE_now = np.array([vxE, vyE]) / max(1e-12, np.hypot(vxE, vyE))
uM_now = np.array([vxA, vyA]) / max(1e-12, np.hypot(vxA, vyA))
dot_uv_now = float(uE_now[0]*uM_now[0] + uE_now[1]*uM_now[1])
dot_uv_now = np.clip(dot_uv_now, -1.0, 1.0)
ang_between_now = np.degrees(np.arccos(dot_uv_now))
cross_z_now = uE_now[0]*uM_now[1] - uE_now[1]*uM_now[0]
ang_between_signed_now = np.sign(cross_z_now) * ang_between_now
st.metric("Δθ entre flechas (estado actual)", f"{ang_between_signed_now:+.1f}°")

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Gráfico
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
fig = go.Figure()

# Sol
fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", name="Sol",
                         marker=dict(size=12, symbol="circle")))

# Órbitas
fig.add_trace(go.Scatter(x=xE_orb, y=yE_orb, mode="lines", name="Órbita Tierra (1 UA)"))
fig.add_trace(go.Scatter(x=xA_orb, y=yA_orb, mode="lines",
                         name=f"Órbita Meteorito (a={a_ast:.3f} UA, e={e_ast:.3f}, b={b_ast if e_ast<1 else float('nan'):.3f})"))

# Posiciones actuales
fig.add_trace(go.Scatter(x=[xE], y=[yE], mode="markers+text", name=f"Tierra @ t=-{Δ:.0f} d",
                         text=["Tierra"], textposition="top center", marker=dict(size=10, symbol="diamond")))
fig.add_trace(go.Scatter(x=[xA], y=[yA], mode="markers+text", name=f"Meteoro @ t=-{Δ:.0f} d",
                         text=["Meteorito"], textposition="bottom center", marker=dict(size=10, symbol="x")))

# Distancia
fig.add_trace(go.Scatter(x=[xE, xA], y=[yE, yA], mode="lines",
                         name=f"Distancia = {dist:.6f} UA", line=dict(dash="dash")))

# Flechas
speed_scale = st.slider("Escala visual de flechas (UA)", 0.01, 0.20, 0.06, 0.005)
add_arrow(fig, xE, yE, vxE, vyE, scale=speed_scale, name="v_Tierra", color="white")
add_arrow(fig, xA, yA, vxA, vyA, scale=speed_scale, name="v_Meteorito", color="white")

# Si Δ=0, dibuja el arco del ángulo en el punto de impacto (usando direcciones en t=0)
if float(days_before) == 0.0:
    vE0_u = vE0 / np.linalg.norm(vE0); vM0_u = vM0 / np.linalg.norm(vM0)
    Larc = speed_scale * 1.25; n_arc = 60
    dphi = np.arctan2(vM0_u[1], vM0_u[0]) - np.arctan2(vE0_u[1], vE0_u[0])
    thetas = np.linspace(0.0, dphi, n_arc)
    x_arc, y_arc = [], []
    for th in thetas:
        ux, uy = rot2d(vE0_u[0], vE0_u[1], th)
        x_arc.append(r0[0] + Larc * ux); y_arc.append(r0[1] + Larc * uy)
    fig.add_trace(go.Scatter(x=x_arc, y=y_arc, mode="lines", name="Δθ (impacto)", line=dict(dash="dot")))
    dot0 = float(vE0_u[0]*vM0_u[0] + vE0_u[1]*vM0_u[1]); dot0 = np.clip(dot0, -1.0, 1.0)
    ang0 = np.degrees(np.arccos(dot0)); cross0 = vE0_u[0]*vM0_u[1] - vE0_u[1]*vM0_u[0]
    ang0_signed = np.sign(cross0) * ang0
    fig.add_annotation(x=x_arc[-1], y=y_arc[-1], text=f"Δθ = {ang0_signed:+.1f}°", showarrow=False)

# Estilo
max_r = np.nanmax([
    np.max(np.hypot(xE_orb, yE_orb)),
    np.max(np.hypot(xA_orb, yA_orb)) if np.isfinite(a_ast) and e_ast < 1 else 1.5,
    np.hypot(xA, yA), np.hypot(xE, yE)
])
margin = 0.15 * max_r
fig.update_layout(
    width=980, height=760,
    xaxis=dict(scaleanchor="y", scaleratio=1, title="x [UA]", range=[-max_r - margin, max_r + margin]),
    yaxis=dict(title="y [UA]", range=[-max_r - margin, max_r + margin]),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    title=f"t = -{Δ:.0f} días — Distancia Tierra–Meteorito = {dist:.6f} UA",
    hovermode="closest", paper_bgcolor="black", plot_bgcolor="black",
)
fig.update_xaxes(showgrid=True, gridcolor="#333", zeroline=False, color="white")
fig.update_yaxes(showgrid=True, gridcolor="#333", zeroline=False, color="white")
st.plotly_chart(fig, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Velocidad relativa de impacto y energía transferida
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Velocidades en t=0 para calcular el impacto
vE0_kms = vE_mag0_AUday * KM_PER_AU / SECONDS_PER_DAY
vM0_kms = vM_mag0_AUday * KM_PER_AU / SECONDS_PER_DAY
vE0_vec_kms = vE0 * KM_PER_AU / SECONDS_PER_DAY
vM0_vec_kms = vM0 * KM_PER_AU / SECONDS_PER_DAY

v_rel_vec_kms = vM0_vec_kms - vE0_vec_kms
v_rel_kms = float(np.hypot(v_rel_vec_kms[0], v_rel_vec_kms[1]))  # km/s

# Masa del meteorito (esfera): m = (π/6) ρ d^3
volume = (np.pi/6.0) * (diam_m**3)
m_kg = rho * volume

# Energía de impacto (en el marco de la Tierra): E = 1/2 m v_rel^2
E_J = 0.5 * m_kg * (v_rel_kms * 1e3)**2
E_ton_TNT = E_J / J_PER_TON_TNT
E_Mt_TNT = E_ton_TNT / 1e6

st.subheader("Energía de impacto (marco de la Tierra)")
c7, c8, c9 = st.columns(3)
with c7:
    st.metric("Velocidad relativa de impacto", f"{v_rel_kms:.2f} km/s")
with c8:
    st.metric("Energía", f"{E_J:,.3e} J")
with c9:
    st.metric("Equivalente TNT", f"{E_Mt_TNT:.2f} Mt")

st.caption(
    "La energía se calcula como \(E=\\tfrac12 m v_{rel}^2\), donde \(v_{rel}\) es la velocidad del meteorito "
    "respecto a la Tierra en el instante del impacto (t=0)."
)

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Conservación de la energía orbital (chequeo)
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Tierra (a=1 UA)
rE_now = 1.0
vE2_now = vxE*vxE + vyE*vyE
eps_left_E  = 0.5 * vE2_now - MU_SUN / rE_now
eps_right_E = - MU_SUN / (2 * 1.0)
res_E = eps_left_E - eps_right_E

# Meteorito (a = a_ast)
vA2_now = vxA*vxA + vyA*vyA
eps_left_A  = 0.5 * vA2_now - MU_SUN / max(1e-12, r_now)
eps_right_A = - MU_SUN / (2 * a_ast) if np.isfinite(a_ast) else np.nan
res_A = eps_left_A - eps_right_A

with st.expander("Chequeo: conservación de energía orbital específica"):
    st.markdown(
        f"- **Tierra**:  v²/2 − μ/r = `{eps_left_E:.8f}`  •  −μ/(2a) = `{eps_right_E:.8f}`  •  residuo = `{res_E:.2e}`  \n"
        f"- **Meteorito**: v²/2 − μ/r = `{eps_left_A:.8f}`  •  −μ/(2a) = `{eps_right_A:.8f}`  •  residuo = `{res_A:.2e}`"
    )

# CAD seleccionado (si lo hay)
sel = st.session_state.get('cad_selected')
if sel:
    st.subheader("Acercamiento seleccionado (JPL CAD)")
    st.write(
        f"**Objeto:** {sel.get('fullname') or sel.get('des')}  \n"
        f"**Fecha (CD):** {sel.get('cd')}  \n"
        f"**Distancia mínima:** {sel.get('dist')} UA  \n"
        f"**Velocidad relativa:** {sel.get('v_rel')} km/s"
    )
    st.caption("Nota: El panel CAD es informativo; el cálculo orbital/energía usa tus controles Δθ y |v_m|.")

