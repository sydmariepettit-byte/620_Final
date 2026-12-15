
import numpy as np
import plotly.graph_objects as go


# ==================================================
# DOWLING HALL FOOTBRIDGE REFERENCE GEOMETRY
# ==================================================

LENGTH = 44.0
WIDTH = 3.7
SPAN_LENGTH = 22.0
TRUSS_DEPTH = 1.63

DECK_THICKNESS = 0.102

# Approximate panelization based on the published
# bridge illustrations. Not fabrication dimensions.
N_PANELS = 12

Y_LEFT = -WIDTH / 2
Y_RIGHT = WIDTH / 2

Z_BOTTOM = 0.0
Z_TOP = TRUSS_DEPTH


# ==================================================
# SIMULATED MODE SHAPES
# ==================================================

def mode_shape(x, mode):

    x = np.asarray(x, dtype=float)

    values = np.zeros_like(x)

    for i, position in enumerate(x):

        if position <= SPAN_LENGTH:
            local_x = position / SPAN_LENGTH
            span_number = 0
        else:
            local_x = (position - SPAN_LENGTH) / SPAN_LENGTH
            span_number = 1

        # Approximate vertical mode shape.
        shape = np.sin(mode * np.pi * local_x)

        # Alternate the relative direction of the
        # second span for selected illustrative modes.
        if span_number == 1 and mode % 2 == 0:
            shape *= -1

        values[i] = shape

    return values


# ==================================================
# CREATE LINE SEGMENTS
# ==================================================

def add_member(x_values, y_values, z_values,
               xs, ys, zs, displacement):

    for i in range(len(xs)):

        x_values.extend([xs[i], ys[i], None])
        y_values.extend([ys[i], zs[i], None])
        z_values.extend([zs[i], displacement[i], None])



def create_bridge_figure(
    mode=0,
    deformation_scale=1.0,
    show_supports=True
):

    fig = go.Figure()

    x_nodes = np.linspace(0, LENGTH, N_PANELS + 1)

    def displacement(x):
        if mode == 0:
            return 0.0

        return (
            deformation_scale
            * mode_shape([x], mode)[0]
        )

    # ------------------------------------------
    # DEFORMATION SEVERITY
    # ------------------------------------------

    raw_displacements = np.array([
        abs(displacement(x)) for x in x_nodes
    ])

    max_disp = max(raw_displacements.max(), 1e-9)

    def severity(x):
        return abs(displacement(x)) / max_disp

    # Blue = low, yellow = moderate, red = high
    colors = [
        "#2166AC",
        "#67A9CF",
        "#FEE08B",
        "#F46D43",
        "#D73027"
    ]

    def severity_color(value):
        index = min(int(value * 5), 4)
        return colors[index]

    # ------------------------------------------
    # 1. DECK - SUBDIVIDED TO FOLLOW THE TRUSSES
    # ------------------------------------------

    dx = x_nodes

    deck_x = []
    deck_y = []
    deck_z = []
    deck_intensity = []

    for x in dx:

        d = displacement(x)
        s = severity(x)

        deck_x.extend([x, x, x, x])
        deck_y.extend([
            Y_LEFT, Y_RIGHT, Y_LEFT, Y_RIGHT
        ])
        deck_z.extend([
            d,
            d,
            d - DECK_THICKNESS,
            d - DECK_THICKNESS
        ])

        deck_intensity.extend([s, s, s, s])

    deck_i, deck_j, deck_k = [], [], []

    for n in range(len(dx) - 1):

        a = 4 * n
        b = 4 * (n + 1)

        # Top surface
        deck_i.extend([a, a, b])
        deck_j.extend([a + 1, b + 1, b + 3])
        deck_k.extend([b + 1, b + 2, a + 1])

        # Bottom surface
        deck_i.extend([a + 2, a + 2, b + 2])
        deck_j.extend([a + 3, b + 3, b + 3])
        deck_k.extend([b + 3, b + 2, a + 3])

        # Left and right edges
        deck_i.extend([a, a + 2])
        deck_j.extend([b, b + 2])
        deck_k.extend([b + 2, a])

    fig.add_trace(
        go.Mesh3d(
            x=deck_x,
            y=deck_y,
            z=deck_z,
            i=deck_i,
            j=deck_j,
            k=deck_k,
            intensity=deck_intensity,
            intensitymode="vertex",
            colorscale=[
                [0.0, "#2166AC"],
                [0.25, "#67A9CF"],
                [0.5, "#FEE08B"],
                [0.75, "#F46D43"],
                [1.0, "#D73027"]
            ],
            cmin=0,
            cmax=1,
            showscale=True,
            colorbar=dict(
                title="Deformation<br>severity",
                tickvals=[0, 0.5, 1],
                ticktext=["Low", "Moderate", "High"]
            ),
            opacity=0.95,
            name="Concrete deck"
        )
    )

    # ------------------------------------------
    # 2. STEEL TRUSS MEMBERS
    # ------------------------------------------

    members = []

    for y in [Y_LEFT, Y_RIGHT]:

        # Top and bottom chords
        for z_level in [Z_BOTTOM, Z_TOP]:

            for i in range(N_PANELS):

                members.append((
                    x_nodes[i], y, z_level,
                    x_nodes[i + 1], y, z_level
                ))

        # Vertical members
        for i in range(N_PANELS + 1):

            members.append((
                x_nodes[i], y, Z_BOTTOM,
                x_nodes[i], y, Z_TOP
            ))

        # Diagonal members
        for i in range(N_PANELS):

            if i % 2 == 0:

                members.append((
                    x_nodes[i], y, Z_BOTTOM,
                    x_nodes[i + 1], y, Z_TOP
                ))

            else:

                members.append((
                    x_nodes[i], y, Z_TOP,
                    x_nodes[i + 1], y, Z_BOTTOM
                ))

    # Group steel members by deformation severity
    for level in range(5):

        sx, sy, sz = [], [], []

        for x1, y1, z1, x2, y2, z2 in members:

            d1 = displacement(x1)
            d2 = displacement(x2)

            average_severity = (
                severity(x1) + severity(x2)
            ) / 2

            member_level = min(
                int(average_severity * 5), 4
            )

            if member_level != level:
                continue

            sx.extend([x1, x2, None])
            sy.extend([y1, y2, None])
            sz.extend([
                z1 + d1,
                z2 + d2,
                None
            ])

        fig.add_trace(
            go.Scatter3d(
                x=sx,
                y=sy,
                z=sz,
                mode="lines",
                line=dict(
                    color=colors[level],
                    width=5
                ),
                name=[
                    "Very low",
                    "Low",
                    "Moderate",
                    "High",
                    "Very high"
                ][level],
                showlegend=True,
                hoverinfo="name"
            )
        )

    # ------------------------------------------
    # 3. TRANSVERSE DECK SUPPORTS
    # ------------------------------------------

    floor_x, floor_y, floor_z = [], [], []

    for x in x_nodes:

        d = displacement(x)

        floor_x.extend([x, x, None])
        floor_y.extend([Y_LEFT, Y_RIGHT, None])
        floor_z.extend([
            d - DECK_THICKNESS,
            d - DECK_THICKNESS,
            None
        ])

    fig.add_trace(
        go.Scatter3d(
            x=floor_x,
            y=floor_y,
            z=floor_z,
            mode="lines",
            line=dict(color="#526477", width=3),
            name="Deck cross-members"
        )
    )

    # ------------------------------------------
    # 4. FIXED SUPPORT PIERS
    # ------------------------------------------

    if show_supports:

        for x in [0, SPAN_LENGTH, LENGTH]:

            pier_width = 0.75
            pier_bottom = -3.5
            pier_top = -DECK_THICKNESS

            xp = [
                x - pier_width / 2,
                x + pier_width / 2,
                x + pier_width / 2,
                x - pier_width / 2,
                x - pier_width / 2,
                x + pier_width / 2,
                x + pier_width / 2,
                x - pier_width / 2
            ]

            yp = [
                Y_LEFT, Y_LEFT, Y_RIGHT, Y_RIGHT,
                Y_LEFT, Y_LEFT, Y_RIGHT, Y_RIGHT
            ]

            zp = [
                pier_bottom, pier_bottom,
                pier_bottom, pier_bottom,
                pier_top, pier_top,
                pier_top, pier_top
            ]

            fig.add_trace(
                go.Mesh3d(
                    x=xp,
                    y=yp,
                    z=zp,
                    i=[0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3],
                    j=[1, 2, 6, 7, 5, 4, 5, 6, 6, 7, 7, 4],
                    k=[2, 3, 5, 6, 1, 5, 6, 2, 7, 3, 4, 0],
                    color="#A47758",
                    opacity=1,
                    name="Fixed support pier",
                    showlegend=False
                )
            )

    # ------------------------------------------
    # 5. CENTERED 3D VIEW
    # ------------------------------------------

    title = (
        "Dowling Hall Footbridge - Undeformed"
        if mode == 0
        else f"Simulated Mode {mode}"
    )

    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor="center"
        ),
        height=700,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=65, b=20),
        scene=dict(
            xaxis=dict(
                title="Bridge Length (m)",
                range=[0, LENGTH]
            ),
            yaxis=dict(
                title="Bridge Width (m)",
                range=[-3, 3]
            ),
            zaxis=dict(
                title="Elevation (m)"
            ),
            aspectmode="manual",
            aspectratio=dict(
                x=3.5,
                y=0.45,
                z=0.65
            ),
            camera=dict(
                eye=dict(x=1.6, y=-2.0, z=1.1),
                center=dict(x=0, y=0, z=0)
            )
        ),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.08
        )
    )

    return fig
