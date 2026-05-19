import numpy as np
import pandas as pd
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.colors import Normalize

# =============================================================
# ЗАГРУЗКА ДАННЫХ
# =============================================================

df = pd.read_csv("rssi.csv")

x    = df["x"].values
y    = df["y"].values
rssi = df["rssi"].values


x_min = 0
x_max = 10
y_min = 0
y_max = 30



polygon_norm = np.array([
    [0.2924, 0.9266], 
    [0.9103, 0.9266], 
    [0.8635, 0.9266], 
    [0.8635, 0.5906],
    [0.6602, 0.5906],  
    [0.6602, 0.4614],
    [0.5302, 0.4614],  
    [0.5302, 0.0245],  
    [0.1228, 0.0245],  
    [0.1228, 0.8984],   
])

# Масштабируем в координаты данных
apartment_polygon = np.column_stack([
    x_min + polygon_norm[:, 0] * (x_max - x_min),
    y_min + polygon_norm[:, 1] * (y_max - y_min),
])

# =============================================================
# ИНТЕРПОЛЯЦИЯ НА СЕТКУ
# =============================================================

GRID_STEPS = 300

grid_x, grid_y = np.mgrid[
    x_min : x_max : GRID_STEPS * 1j,
    y_min : y_max : GRID_STEPS * 1j,
]

grid_rssi = griddata(
    (x, y),
    rssi,
    (grid_x, grid_y),
    method="cubic",
)

# =============================================================
# МАСКА — обнуляем всё за пределами квартиры
# =============================================================

path = Path(apartment_polygon)
grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
inside = path.contains_points(grid_points).reshape(grid_x.shape)
grid_rssi_masked = np.where(inside, grid_rssi, np.nan)

# =============================================================
# ВИЗУАЛИЗАЦИЯ
# =============================================================

floor_plan = plt.imread("flat2.jpg")

fig, ax = plt.subplots(figsize=(9, 13))

# 1. Фон — план квартиры
ax.imshow(
    floor_plan,
    extent=(x_min, x_max, y_min, y_max),
    origin="upper",
    aspect="auto",
)

# 2. Heatmap поверх плана
heatmap = ax.imshow(
    grid_rssi_masked.T,
    extent=(x_min, x_max, y_min, y_max),
    origin="lower",
    cmap="jet",
    alpha=0.55,
    aspect="auto",
    norm=Normalize(vmin=np.nanmin(rssi), vmax=np.nanmax(rssi)),
)

# 3. Точки измерений
ax.scatter(
    x, y,
    c="black",
    edgecolors="white",
    s=80,
    zorder=5,
    label="Точки измерений",
)

# 4. Граница квартиры (пунктир)
poly_closed = np.vstack([apartment_polygon, apartment_polygon[0]])
ax.plot(
    poly_closed[:, 0],
    poly_closed[:, 1],
    color="white",
    linewidth=1.2,
    linestyle="--",
    alpha=0.7,
    label="Граница квартиры",
)

# Оформление
cbar = plt.colorbar(heatmap, ax=ax, fraction=0.030, pad=0.02)
cbar.set_label("RSSI (dBm)", fontsize=12)

ax.set_title("Карта мощности Wi-Fi сигнала", fontsize=14, fontweight="bold")
ax.set_xlabel("X координата", fontsize=11)
ax.set_ylabel("Y координата", fontsize=11)
ax.legend(loc="upper left", fontsize=9)

plt.tight_layout()
plt.savefig("wifi_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

print("Готово! Карта сохранена в wifi_heatmap.png")