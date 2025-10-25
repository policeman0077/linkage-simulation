import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import RadioButtons, TextBox

# ------------------ Global Variables ------------------
# mode can be one of: "Auto", "Drag", "Crank Input", "Link Input"
mode = "Auto"
current_theta = 0.0  # in radians (crank angle)
current_phi = 0.0    # in radians (relative angle between crank and link)
dragging = False

# ------------------ Mechanism Parameters ------------------
r = 1.0          # Crank radius (blue link)
l = 3          # Connecting rod length (green link; fixed)
omega = 1.0      # Angular speed for auto mode (rad/s)
dt = 0.05        # Time step for simulation

# Auto-mode precomputed arrays:
t_max = 10
t = np.arange(0, t_max, dt)
theta_auto = omega * t             # Auto mode crank angles (radians)
theta_deg_auto = np.degrees(theta_auto)

# In auto mode, slider displacement is computed using:
#   x_slider = r*cos(theta) + sqrt(l^2 - (r*sin(theta))^2)
x_slider_auto = r * np.cos(theta_auto) + np.sqrt(l**2 - (r * np.sin(theta_auto))**2)

# Overall slider displacement range (for display)
x_min = np.min(x_slider_auto)
x_max = np.max(x_slider_auto)
x_mid = (x_min + x_max) / 2

# Crank endpoint coordinates in auto mode:
x_crank_auto = r * np.cos(theta_auto)
y_crank_auto = r * np.sin(theta_auto)

# ------------------ Kinematic Helper Functions ------------------
def compute_crank_link_angle(theta_val):
    x_slider = r * np.cos(theta_val) + np.sqrt(l**2 - (r * np.sin(theta_val))**2)
    gamma = np.arctan2(-r * np.sin(theta_val), x_slider - r * np.cos(theta_val))
    diff = np.abs((theta_val - gamma + np.pi) % (2 * np.pi) - np.pi)
    return np.pi - diff  # Returns the real (internal) crank–link angle.


# For auto mode, compute the corresponding relative angle array:
phi_auto = np.array([compute_crank_link_angle(th) for th in theta_auto])
phi_deg_auto = np.degrees(phi_auto)

def compute_auto_state(theta_val):
    """Compute state in auto mode: slider x-position, crank endpoint, and relative angle."""
    x_slider = r * np.cos(theta_val) + np.sqrt(l**2 - (r * np.sin(theta_val))**2)
    x_crank = r * np.cos(theta_val)
    y_crank = r * np.sin(theta_val)
    phi_val = compute_crank_link_angle(theta_val)
    return x_slider, x_crank, y_crank, phi_val

def compute_manual_state(theta_val, phi_val):
    """
    For manual mode, using the user-specified angles:
         x_slider = r*cosθ + l*cos(θ + φ)
         y_slider = r*sinθ + l*sin(θ + φ)
    (Ideally, y_slider should be 0.)
    """
    x_crank = r * np.cos(theta_val)
    y_crank = r * np.sin(theta_val)
    x_slider = r * np.cos(theta_val) + l * np.cos(theta_val + phi_val)
    y_slider = r * np.sin(theta_val) + l * np.sin(theta_val + phi_val)
    return x_slider, x_crank, y_crank, phi_val, y_slider

def find_theta_for_phi(phi_target, tol=1e-6):
    """
    Given a target relative angle (phi_target in radians), find θ in [0, pi/2]
    such that compute_crank_link_angle(θ) = phi_target using bisection.
    """
    a = 0.0
    b = np.pi / 2
    while b - a > tol:
        mid = (a + b) / 2
        phi_mid = compute_crank_link_angle(mid)
        if phi_mid < phi_target:
            a = mid
        else:
            b = mid
    return (a + b) / 2

# ------------------ Create Figure and Axes ------------------
# We'll split the figure into four regions:
# Region 1: Top 10% for mode selection.
# Region 2: Next 35% for mechanism animation.
# Region 3: Next 15% for input boxes (stacked vertically, centered).
# Region 4: Bottom 40% for relationship graphs.

fig = plt.figure(figsize=(8, 12))

# Region 1: Mode Selection (Top)
ax_mode = fig.add_axes([0.1, 0.88, 0.8, 0.08])
mode_radio = RadioButtons(ax_mode, ('Auto', 'Drag', 'Crank Input', 'Link Input'))
def mode_radio_callback(label):
    global mode
    mode = label
    if label == "Crank Input":
        angle_textbox.ax.patch.set_facecolor('white')
        link_textbox.ax.patch.set_facecolor('lightgrey')
    elif label == "Link Input":
        angle_textbox.ax.patch.set_facecolor('lightgrey')
        link_textbox.ax.patch.set_facecolor('white')
    else:
        angle_textbox.ax.patch.set_facecolor('lightgrey')
        link_textbox.ax.patch.set_facecolor('lightgrey')
    fig.canvas.draw_idle()
mode_radio.on_clicked(mode_radio_callback)

# Region 2: Mechanism Animation (Middle)
ax_mech = fig.add_axes([0.1, 0.45, 0.8, 0.35])
ax_mech.set_xlim(-l, l + r + 1)
ax_mech.set_ylim(-l, l)
ax_mech.set_aspect('equal')
ax_mech.set_title('Slider-Crank Mechanism')
ax_mech.grid(True)
origin = (0, 0)
slider_y = 0  # slider is constrained to y = 0

# Plot elements for mechanism:
crank_line, = ax_mech.plot([], [], 'o-', lw=3, color='blue')
rod_line, = ax_mech.plot([], [], 'o-', lw=3, color='green')
slider_marker, = ax_mech.plot([], [], 's', markersize=15, color='red')

# Text objects on mechanism:
text_angle = ax_mech.text(0.05, 0.95, "", transform=ax_mech.transAxes, fontsize=12, verticalalignment='top')
text_slider = ax_mech.text(0.05, 0.90, "", transform=ax_mech.transAxes, fontsize=12, verticalalignment='top')
text_link = ax_mech.text(0.05, 0.85, "", transform=ax_mech.transAxes, fontsize=12, verticalalignment='top')
text_mid  = ax_mech.text(0.05, 0.80, "", transform=ax_mech.transAxes, fontsize=12, verticalalignment='top')
text_error = ax_mech.text(0.05, 0.75, "", transform=ax_mech.transAxes, fontsize=12, verticalalignment='top')

# Region 3: Input Boxes Underneath Mechanism (stacked vertically, centered)
ax_in1 = fig.add_axes([0.35, 0.32, 0.3, 0.06])
angle_textbox = TextBox(ax_in1, 'Crank Angle (°):', initial="0.0")
ax_in2 = fig.add_axes([0.35, 0.24, 0.3, 0.06])
link_textbox = TextBox(ax_in2, 'Crank-Link Angle (°):', initial="0.0")

def submit_crank_angle(text):
    global current_theta, current_phi, mode
    if mode != "Crank Input":
        return
    try:
        angle_deg = float(text)
        current_theta = np.radians(angle_deg)
        computed_phi = compute_crank_link_angle(current_theta)
        current_phi = computed_phi
        link_textbox.set_val(f"{np.degrees(computed_phi):.1f}")
        fig.canvas.draw_idle()
    except ValueError:
        pass

def submit_link_angle(text):
    global current_theta, current_phi, mode
    if mode != "Link Input":
        return
    try:
        phi_deg = float(text)
        current_phi = np.radians(phi_deg)
        new_theta = find_theta_for_phi(current_phi)
        current_theta = new_theta
        angle_textbox.set_val(f"{np.degrees(new_theta):.1f}")
        fig.canvas.draw_idle()
    except ValueError:
        pass

angle_textbox.on_submit(submit_crank_angle)
link_textbox.on_submit(submit_link_angle)

# Region 4: Relationship Graphs (Bottom)
ax_graph1 = fig.add_axes([0.1, 0.05, 0.35, 0.12])
ax_graph1.set_title('Crank Angle vs. Slider Displacement')
ax_graph1.set_xlabel('Crank Angle (°)')
ax_graph1.set_ylabel('Slider Displacement')
ax_graph1.grid(True)
curve1, = ax_graph1.plot(theta_deg_auto, x_slider_auto, 'r-', lw=2, label='Curve (Auto)')
marker1, = ax_graph1.plot([], [], 'ko', markersize=8, label='Current')
ax_graph1.legend()
ax_graph1.set_xlim(0, 360)  # Limit crank angle to 0-360 degrees

ax_graph2 = fig.add_axes([0.55, 0.05, 0.35, 0.12])
ax_graph2.set_title('Crank-Link Angle vs. Slider Displacement')
ax_graph2.set_xlabel('Crank-Link Angle (°)')
ax_graph2.set_ylabel('Slider Displacement')
ax_graph2.grid(True)
curve2, = ax_graph2.plot(phi_deg_auto, x_slider_auto, 'b-', lw=2, label='Curve (Auto)')
marker2, = ax_graph2.plot([], [], 'ko', markersize=8, label='Current')
ax_graph2.legend()

# ------------------ Animation Update Function ------------------
def init():
    crank_line.set_data([], [])
    rod_line.set_data([], [])
    slider_marker.set_data([], [])
    text_angle.set_text("")
    text_slider.set_text("")
    text_link.set_text("")
    text_mid.set_text("")
    text_error.set_text("")
    marker1.set_data([], [])
    marker2.set_data([], [])
    return (crank_line, rod_line, slider_marker, text_angle, text_slider,
            text_link, text_mid, text_error, marker1, marker2)

def update(frame):
    global current_theta, current_phi
    if mode == "Auto":
        theta_i = theta_auto[frame]
        current_theta = theta_i
        x_s, x_c, y_c, phi_val = compute_auto_state(theta_i)
        current_phi = phi_val
    elif mode == "Drag":
        theta_i = current_theta
        computed_phi = compute_crank_link_angle(theta_i)
        current_phi = computed_phi
        x_s, x_c, y_c, _ = compute_auto_state(theta_i)
        phi_val = computed_phi
    elif mode == "Crank Input":
        theta_i = current_theta
        computed_phi = compute_crank_link_angle(theta_i)
        current_phi = computed_phi
        x_s, x_c, y_c, _ = compute_auto_state(theta_i)
        phi_val = computed_phi
    elif mode == "Link Input":
        theta_i = find_theta_for_phi(current_phi)
        current_theta = theta_i
        x_s, x_c, y_c, _ = compute_auto_state(theta_i)
        phi_val = current_phi

    crank_line.set_data([origin[0], x_c], [origin[1], y_c])
    rod_line.set_data([x_c, x_s], [y_c, slider_y])
    slider_marker.set_data([x_s], [slider_y])
    
    text_angle.set_text(f"Crank Angle: {np.degrees(theta_i):.1f}°")
    text_slider.set_text(f"Slider Displacement: {x_s:.2f} units")
    text_link.set_text(f"Crank-Link Angle: {np.degrees(phi_val):.1f}°")
    disp_relative = x_s - x_mid
    text_mid.set_text(f"Disp. from Midpoint: {disp_relative:+.2f} units")
    if mode in ["Drag", "Crank Input", "Link Input"]:
        _, _, _, _, y_s = compute_manual_state(theta_i, phi_val)
        text_error.set_text(f"Vertical Error: {y_s:+.2f} units")
    else:
        text_error.set_text("")

    if mode == "Auto":
        # Update input boxes in auto mode
        angle_textbox.set_val(f"{np.degrees(theta_i):.1f}")
        link_textbox.set_val(f"{np.degrees(phi_val):.1f}")
        marker1.set_data([np.degrees(theta_i)], [x_s])
        marker2.set_data([np.degrees(phi_val)], [x_s])
    else:
        marker1.set_data([np.degrees(theta_i)], [x_s])
        marker2.set_data([np.degrees(current_phi)], [x_s])
    
    return (crank_line, rod_line, slider_marker, text_angle, text_slider,
            text_link, text_mid, text_error, marker1, marker2)


ani = animation.FuncAnimation(fig, update, frames=len(t),
                              init_func=init, interval=dt*1000, blit=True)

# ------------------ Mouse Interaction for Drag Mode ------------------
def on_press(event):
    global dragging
    if mode == "Drag" and event.inaxes == ax_mech:
        dragging = True
        update_manual_theta(event)

def on_motion(event):
    if dragging and mode == "Drag" and event.inaxes == ax_mech:
        update_manual_theta(event)

def on_release(event):
    global dragging
    dragging = False

def update_manual_theta(event):
    global current_theta, current_phi
    if event.xdata is not None and event.ydata is not None:
        current_theta = np.arctan2(event.ydata - origin[1], event.xdata - origin[0])
        computed_phi = compute_crank_link_angle(current_theta)
        current_phi = computed_phi
        angle_textbox.set_val(f"{np.degrees(current_theta):.1f}")
        link_textbox.set_val(f"{np.degrees(computed_phi):.1f}")
        fig.canvas.draw_idle()

fig.canvas.mpl_connect('button_press_event', on_press)
fig.canvas.mpl_connect('motion_notify_event', on_motion)
fig.canvas.mpl_connect('button_release_event', on_release)

plt.show()
